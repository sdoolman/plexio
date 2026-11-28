import logging
import os
from itertools import chain
from time import perf_counter
from typing import Annotated
from urllib.parse import unquote

from aiohttp import ClientError, ClientSession
from fastapi import APIRouter, Depends, HTTPException, Request, Response, status
from redis.asyncio.client import Redis
from yarl import URL

from plexio import __version__
from plexio.dependencies import (
    get_addon_configuration,
    get_cache,
    get_http_client,
    set_sentry_user,
)
from plexio.models import PLEX_TO_STREMIO_MEDIA_TYPE, STREMIO_TO_PLEX_MEDIA_TYPE
from plexio.models.addon import AddonConfiguration
from plexio.models.plex import PlexMediaMeta
from plexio.models.stremio import (
    StremioCatalog,
    StremioCatalogManifest,
    StremioManifest,
    StremioMediaType,
    StremioMetaResponse,
    StremioStreamsResponse,
    StremioSubtitle,
    StremioSubtitlesResponse,
)
from plexio.models.utils import (
    is_rating_key_plexio_id,
    plexio_id_to_guid,
    plexio_id_to_rating_key,
)
from plexio.plex.media_server_api import (
    SORT_OPTIONS,
    get_all_episodes,
    get_collection_media,
    get_media,
    get_media_by_rating_key,
    get_on_deck,
    get_section_media,
    stremio_to_plex_id,
)
from plexio.plex.playback import b64decode_path, proxy_playback, start_keepalive
from plexio.settings import settings
from plexio.stream_cache import (
    cache_get,
    cache_set,
    configuration_cache_namespace,
    deserialize_stream_response,
    resource_cache_key,
    serialize_stream_response,
)

router = APIRouter()
router.dependencies.append(Depends(set_sentry_user))
logger = logging.getLogger(__name__)

RECENT_SORT = 'Date Added (desc)'


def _public_base_url(request: Request) -> str:
    """Resolve the externally reachable base URL for playback proxy links."""
    if settings.base_url:
        candidate = settings.base_url
    else:
        forwarded_proto = (
            request.headers.get('x-forwarded-proto')
            if settings.trust_proxy_headers
            else None
        )
        forwarded_host = (
            request.headers.get('x-forwarded-host')
            if settings.trust_proxy_headers
            else None
        )
        scheme = (
            forwarded_proto.split(',', 1)[0].strip()
            if forwarded_proto
            else request.url.scheme
        )
        host = (
            forwarded_host.split(',', 1)[0].strip()
            if forwarded_host
            else (
                getattr(request.url, 'netloc', None)
                or getattr(request.url, 'authority', None)
            )
        )
        candidate = f'{scheme}://{host}'

    try:
        public_url = URL(candidate)
    except (TypeError, ValueError):
        public_url = URL()
    if (
        public_url.scheme not in {'http', 'https'}
        or not public_url.host
        or public_url.user is not None
        or public_url.query_string
        or public_url.fragment
    ):
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail='Unable to determine the public Plexio URL',
        )
    return str(public_url).rstrip('/')


def _uses_playback_proxy(configuration: AddonConfiguration) -> bool:
    return (
        configuration.report_playback
        and configuration.proxy_streams
        and not settings.disable_stream_proxy
    )


def _uses_playback_keepalive(configuration: AddonConfiguration) -> bool:
    """Report playback to Plex without moving any media through Plexio.

    Plex reaps a session it never sees as playing, so a plain Direct Play URL
    gets dropped part-way through on servers that limit paused sessions. This
    mode keeps the timeline going while the player talks to Plex directly.
    """
    return (
        configuration.report_playback
        and not configuration.proxy_streams
        and not settings.disable_stream_proxy
    )


def _sections_of_type(configuration, stremio_type):
    return [
        s
        for s in configuration.sections
        if PLEX_TO_STREMIO_MEDIA_TYPE.get(s.type) == stremio_type
    ]


async def _map_on_deck(http, items, configuration, stremio_type):
    """Map raw Plex On Deck items to Stremio catalog metas of one type.

    In-progress movies map directly; on-deck episodes are mapped up to their
    parent series (deduped) so the row shows shows, not loose episodes."""
    configured = {s.key for s in _sections_of_type(configuration, stremio_type)}
    metas = []
    seen = set()
    for item in items:
        section = str(item.get('librarySectionID', ''))
        if configured and section not in configured:
            continue
        if stremio_type == StremioMediaType.movie and item.get('type') == 'movie':
            if not item.get('guid'):
                continue
            metas.append(PlexMediaMeta(**item).to_stremio_meta_review(configuration))
        elif stremio_type == StremioMediaType.series and item.get('type') == 'episode':
            show_guid = item.get('grandparentGuid')
            if not show_guid or show_guid in seen:
                continue
            seen.add(show_guid)
            resolved = await get_media(
                client=http,
                url=configuration.discovery_url,
                token=configuration.access_token,
                guid=show_guid,
                get_only_first=True,
            )
            if resolved:
                metas.append(resolved[0].to_stremio_meta_review(configuration))
            else:
                show = PlexMediaMeta(
                    guid=show_guid,
                    type='show',
                    title=item.get('grandparentTitle', ''),
                    thumb=item.get('grandparentThumb'),
                    librarySectionID=section,
                    addedAt=item.get('addedAt', 0),
                )
                metas.append(show.to_stremio_meta_review(configuration))
    return metas


async def _recently_added(http, configuration, stremio_type, skip):
    """Recently added top-level items across configured sections of a type,
    merged and sorted by date added. Reuses the section-media call with an
    addedAt:desc sort, so it returns movies/shows, never loose episodes."""
    results = []
    for section in _sections_of_type(configuration, stremio_type):
        results.extend(
            await get_section_media(
                client=http,
                url=configuration.discovery_url,
                token=configuration.access_token,
                section_id=section.key,
                search='',
                skip=skip,
                sort=RECENT_SORT,
            )
        )
    results.sort(key=lambda m: m.added_at, reverse=True)
    return [m.to_stremio_meta_review(configuration) for m in results[:100]]


@router.get('/manifest.json', response_model_exclude_none=True)
@router.get('/{session_id}/manifest.json', response_model_exclude_none=True)
@router.get(
    '/{installation_id}/{base64_cfg}/manifest.json', response_model_exclude_none=True
)
async def get_manifest(
    configuration: Annotated[
        AddonConfiguration | None,
        Depends(get_addon_configuration),
    ],
    installation_id: str | None = None,
    session_id: str | None = None,
) -> StremioManifest:
    catalogs = []
    description = 'Play movies and series from plex.tv.'
    name = 'Plexio'

    if configuration is not None:
        has_movie = any(
            PLEX_TO_STREMIO_MEDIA_TYPE.get(s.type) == StremioMediaType.movie
            for s in configuration.sections
        )
        has_series = any(
            PLEX_TO_STREMIO_MEDIA_TYPE.get(s.type) == StremioMediaType.series
            for s in configuration.sections
        )
        hub_extra = [{'name': 'skip', 'isRequired': False}]
        sv = configuration.server_name
        if has_movie:
            catalogs.append(
                StremioCatalogManifest(
                    id='plexio-ondeck',
                    type=StremioMediaType.movie,
                    name=f'Continue Watching - Movies | {sv}',
                    extra=hub_extra,
                ),
            )
        if has_series:
            catalogs.append(
                StremioCatalogManifest(
                    id='plexio-ondeck',
                    type=StremioMediaType.series,
                    name=f'Continue Watching - Shows | {sv}',
                    extra=hub_extra,
                ),
            )
        if has_movie:
            catalogs.append(
                StremioCatalogManifest(
                    id='plexio-recent',
                    type=StremioMediaType.movie,
                    name=f'Recently Added - Movies | {sv}',
                    extra=hub_extra,
                ),
            )
        if has_series:
            catalogs.append(
                StremioCatalogManifest(
                    id='plexio-recent',
                    type=StremioMediaType.series,
                    name=f'Recently Added - Shows | {sv}',
                    extra=hub_extra,
                ),
            )
        for section in configuration.sections:
            catalogs.append(
                StremioCatalogManifest(
                    id=section.key,
                    type=PLEX_TO_STREMIO_MEDIA_TYPE[section.type],
                    name=f'{configuration.server_name} | {section.title}',
                    extra=[
                        {'name': 'skip', 'isRequired': False},
                        {'name': 'search', 'isRequired': False},
                        {'name': 'sort', 'options': list(SORT_OPTIONS.keys())},
                    ],
                ),
            )
        for collection in configuration.configured_collections:
            section_title = next(
                section.title
                for section in configuration.sections
                if section.key == collection.section_key
            )
            catalogs.append(
                StremioCatalogManifest(
                    id=collection.catalog_id,
                    type=PLEX_TO_STREMIO_MEDIA_TYPE[collection.type],
                    name=f'Collection: {collection.title} ({section_title}) | {sv}',
                    extra=[{'name': 'skip', 'isRequired': False}],
                ),
            )

        name += f' ({configuration.server_name})'
        description += f' Your installation ID: {installation_id or session_id}'

    return StremioManifest(
        id='com.stremio.plexio',
        version=__version__,
        description=description,
        name=name,
        resources=[
            'stream',
            'catalog',
            'subtitles',
            {
                'name': 'meta',
                'types': ['movie', 'series'],
                'idPrefixes': ['plexio'],
            },
        ],
        types=[StremioMediaType.movie, StremioMediaType.series],
        catalogs=catalogs,
        idPrefixes=['tt', 'plexio'],
        behaviorHints={
            'configurable': True,
            'configurationRequired': configuration is None,
        },
    )


@router.get(
    '/{session_id}/catalog/{stremio_type}/{catalog_id}.json',
    response_model_exclude_none=True,
)
@router.get(
    '/{session_id}/catalog/{stremio_type}/{catalog_id}/{extra}.json',
    response_model_exclude_none=True,
)
@router.get(
    '/{installation_id}/{base64_cfg}/catalog/{stremio_type}/{catalog_id}.json',
    response_model_exclude_none=True,
)
@router.get(
    '/{installation_id}/{base64_cfg}/catalog/{stremio_type}/{catalog_id}/{extra}.json',
    response_model_exclude_none=True,
)
async def get_catalog(
    http: Annotated[ClientSession, Depends(get_http_client)],
    configuration: Annotated[AddonConfiguration, Depends(get_addon_configuration)],
    stremio_type: StremioMediaType,
    catalog_id: str,
    extra: str = '',
) -> StremioCatalog:
    extras = {}
    for value in extra.split('&'):
        key, separator, item = value.partition('=')
        if separator:
            extras[key] = item
    try:
        skip = max(int(extras.get('skip', 0)), 0)
    except (TypeError, ValueError):
        skip = 0
    if catalog_id == 'plexio-ondeck':
        items = await get_on_deck(
            client=http,
            url=configuration.discovery_url,
            token=configuration.access_token,
        )
        metas = await _map_on_deck(http, items, configuration, stremio_type)
    elif catalog_id == 'plexio-recent':
        metas = await _recently_added(http, configuration, stremio_type, skip)
    elif catalog_id.startswith('plexio-collection-'):
        collection = next(
            (
                item
                for item in configuration.configured_collections
                if item.catalog_id == catalog_id
                and PLEX_TO_STREMIO_MEDIA_TYPE[item.type] == stremio_type
            ),
            None,
        )
        if collection is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND)
        media = await get_collection_media(
            client=http,
            url=configuration.discovery_url,
            token=configuration.access_token,
            rating_key=collection.rating_key,
            skip=skip,
        )
        metas = [item.to_stremio_meta_review(configuration) for item in media]
    else:
        configured_section = next(
            (
                s
                for s in configuration.sections
                if str(s.key) == str(catalog_id)
                and PLEX_TO_STREMIO_MEDIA_TYPE.get(s.type) == stremio_type
            ),
            None,
        )
        if configured_section is None:
            return StremioCatalog(metas=[])
        media = await get_section_media(
            client=http,
            url=configuration.discovery_url,
            token=configuration.access_token,
            section_id=catalog_id,
            search=extras.get('search', ''),
            skip=skip,
            sort=extras.get('sort', 'Title'),
        )
        metas = [m.to_stremio_meta_review(configuration) for m in media]
    return StremioCatalog(metas=metas)


@router.get(
    '/{session_id}/meta/{stremio_type}/{plex_id:path}.json',
    response_model_exclude_none=True,
)
@router.get(
    '/{installation_id}/{base64_cfg}/meta/{stremio_type}/{plex_id:path}.json',
    response_model_exclude_none=True,
)
async def get_meta(
    http: Annotated[ClientSession, Depends(get_http_client)],
    configuration: Annotated[AddonConfiguration, Depends(get_addon_configuration)],
    stremio_type: StremioMediaType,
    plex_id: str,
) -> StremioMetaResponse:
    if not plex_id.startswith('plexio:'):
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND)

    if is_rating_key_plexio_id(plex_id):
        media = await get_media_by_rating_key(
            client=http,
            url=configuration.discovery_url,
            token=configuration.access_token,
            rating_key=plexio_id_to_rating_key(plex_id),
        )
    else:
        # Backward compatibility for previously generated plexio:<base64-guid>
        # links.
        try:
            guid = plexio_id_to_guid(plex_id)
        except ValueError:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND) from None
        media = await get_media(
            client=http,
            url=configuration.discovery_url,
            token=configuration.access_token,
            guid=guid,
            get_only_first=True,
        )
    if not media:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND)
    media = media[0]

    meta = media.to_stremio_meta(configuration)

    if stremio_type == StremioMediaType.series:
        episodes = await get_all_episodes(
            client=http,
            url=configuration.discovery_url,
            token=configuration.access_token,
            key=media.key,
        )
        meta.videos = [e.to_stremio_video_meta(configuration) for e in episodes]
    return StremioMetaResponse(meta=meta)


async def _resolve_rating_key_stream_media(
    *,
    http,
    cache,
    configuration,
    namespace: str,
    stremio_type: StremioMediaType,
    rating_key_value: str,
) -> list[PlexMediaMeta]:
    parts = rating_key_value.split(':')
    if stremio_type != StremioMediaType.series or len(parts) != 3:
        return await get_media_by_rating_key(
            client=http,
            url=configuration.discovery_url,
            token=configuration.access_token,
            rating_key=rating_key_value,
            cache=cache,
            cache_namespace=namespace,
        )

    show_rating_key, season, episode = parts
    shows = await get_media_by_rating_key(
        client=http,
        url=configuration.discovery_url,
        token=configuration.access_token,
        rating_key=show_rating_key,
        cache=cache,
        cache_namespace=namespace,
    )
    if not shows:
        return []
    episodes = await get_all_episodes(
        client=http,
        url=configuration.discovery_url,
        token=configuration.access_token,
        key=shows[0].key,
        cache=cache,
        cache_namespace=namespace,
    )
    episode_rating_key = next(
        (
            item.rating_key
            for item in episodes
            if str(item.parent_index) == season and str(item.index) == episode
        ),
        None,
    )
    if not episode_rating_key:
        return []
    return await get_media_by_rating_key(
        client=http,
        url=configuration.discovery_url,
        token=configuration.access_token,
        rating_key=episode_rating_key,
        cache=cache,
        cache_namespace=namespace,
    )


async def _resolve_stream_media(
    *,
    http,
    cache,
    configuration,
    namespace: str,
    stremio_type: StremioMediaType,
    media_id: str,
) -> list[PlexMediaMeta]:
    if media_id.startswith('tt'):
        plex_id = await stremio_to_plex_id(
            client=http,
            url=configuration.discovery_url,
            token=configuration.access_token,
            cache=cache,
            stremio_id=media_id,
            media_type=STREMIO_TO_PLEX_MEDIA_TYPE[stremio_type],
            cache_namespace=namespace,
        )
        if not plex_id:
            return []
        media_id = plex_id
    elif is_rating_key_plexio_id(media_id):
        return await _resolve_rating_key_stream_media(
            http=http,
            cache=cache,
            configuration=configuration,
            namespace=namespace,
            stremio_type=stremio_type,
            rating_key_value=plexio_id_to_rating_key(media_id),
        )
    elif media_id.startswith('plexio:'):
        try:
            media_id = plexio_id_to_guid(media_id)
        except ValueError:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND) from None

    return await get_media(
        client=http,
        url=configuration.discovery_url,
        token=configuration.access_token,
        guid=media_id,
        cache=cache,
        cache_namespace=namespace,
    )


@router.get(
    '/{session_id}/stream/{stremio_type}/{media_id:path}.json',
    response_model_exclude_none=True,
)
@router.get(
    '/{installation_id}/{base64_cfg}/stream/{stremio_type}/{media_id:path}.json',
    response_model_exclude_none=True,
)
async def get_stream(
    request: Request,
    response: Response,
    http: Annotated[ClientSession, Depends(get_http_client)],
    cache: Annotated[Redis, Depends(get_cache)],
    configuration: Annotated[AddonConfiguration, Depends(get_addon_configuration)],
    stremio_type: StremioMediaType,
    media_id: str,
) -> StremioStreamsResponse:
    started = perf_counter()
    namespace = configuration_cache_namespace(configuration)
    config_path = ''
    if _uses_playback_proxy(configuration) or _uses_playback_keepalive(
        configuration
    ):
        config_path = request.url.path.split('/stream/')[0]
    stream_key = resource_cache_key(
        namespace,
        'stream',
        f'{stremio_type.value}:{media_id}:{config_path}',
    )

    cache_started = perf_counter()
    cached = await cache_get(cache, stream_key) if settings.stream_cache_ttl else None
    cache_ms = (perf_counter() - cache_started) * 1000
    if cached is not None:
        try:
            result = deserialize_stream_response(
                cached,
                configuration.access_token,
            )
        except ValueError:
            logger.warning('Ignoring invalid cached stream response')
        else:
            total_ms = (perf_counter() - started) * 1000
            response.headers['X-Plexio-Cache'] = 'HIT'
            response.headers['Server-Timing'] = (
                f'cache;dur={cache_ms:.1f}, total;dur={total_ms:.1f}'
            )
            logger.info(
                'Stream response type=%s cache=hit streams=%d total_ms=%.1f',
                stremio_type.value,
                len(result.streams),
                total_ms,
            )
            return result

    lookup_started = perf_counter()
    media = await _resolve_stream_media(
        http=http,
        cache=cache,
        configuration=configuration,
        namespace=namespace,
        stremio_type=stremio_type,
        media_id=media_id,
    )
    lookup_ms = (perf_counter() - lookup_started) * 1000

    build_started = perf_counter()
    play_prefix = None
    if _uses_playback_proxy(configuration) or _uses_playback_keepalive(
        configuration
    ):
        base = _public_base_url(request)
        route = 'play' if _uses_playback_proxy(configuration) else 'keepalive'
        play_prefix = f'{base}{config_path}/{route}'
    result = StremioStreamsResponse(
        streams=chain.from_iterable(
            meta.get_stremio_streams(configuration, play_prefix) for meta in media
        ),
    )
    build_ms = (perf_counter() - build_started) * 1000

    cache_write_started = perf_counter()
    await cache_set(
        cache,
        stream_key,
        serialize_stream_response(result, configuration.access_token),
        ttl=settings.stream_cache_ttl,
    )
    cache_ms += (perf_counter() - cache_write_started) * 1000
    total_ms = (perf_counter() - started) * 1000
    response.headers['X-Plexio-Cache'] = 'MISS'
    response.headers['Server-Timing'] = (
        f'cache;dur={cache_ms:.1f}, plex;dur={lookup_ms:.1f}, '
        f'build;dur={build_ms:.1f}, total;dur={total_ms:.1f}'
    )
    logger.info(
        'Stream response type=%s cache=miss streams=%d total_ms=%.1f',
        stremio_type.value,
        len(result.streams),
        total_ms,
    )
    return result


@router.api_route(
    '/{session_id}/play/{rating_key}/{duration}/{part_b64}',
    methods=['GET', 'HEAD'],
)
@router.api_route(
    '/{installation_id}/{base64_cfg}/play/{rating_key}/{duration}/{part_b64}',
    methods=['GET', 'HEAD'],
)
async def get_play(
    request: Request,
    http: Annotated[ClientSession, Depends(get_http_client)],
    configuration: Annotated[AddonConfiguration, Depends(get_addon_configuration)],
    rating_key: str,
    duration: int,
    part_b64: str,
    session_id: str | None = None,
    installation_id: str | None = None,
):
    if configuration is None or not _uses_playback_proxy(configuration):
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND)
    return await proxy_playback(
        request,
        client=http,
        configuration=configuration,
        rating_key=rating_key,
        duration_ms=duration,
        part_key=b64decode_path(part_b64),
        identifier=session_id or installation_id or 'plexio',
    )


@router.api_route(
    '/{session_id}/keepalive/{rating_key}/{duration}/{part_b64}',
    methods=['GET', 'HEAD'],
)
@router.api_route(
    '/{installation_id}/{base64_cfg}/keepalive/{rating_key}/{duration}/{part_b64}',
    methods=['GET', 'HEAD'],
)
async def get_keepalive(
    request: Request,
    http: Annotated[ClientSession, Depends(get_http_client)],
    configuration: Annotated[AddonConfiguration, Depends(get_addon_configuration)],
    rating_key: str,
    duration: int,
    part_b64: str,
    session_id: str | None = None,
    installation_id: str | None = None,
):
    if configuration is None or not _uses_playback_keepalive(configuration):
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND)
    return start_keepalive(
        client=http,
        configuration=configuration,
        rating_key=rating_key,
        duration_ms=duration,
        part_key=b64decode_path(part_b64),
        identifier=session_id or installation_id or 'plexio',
        method=request.method,
    )


TEXT_SUBTITLE_CODECS = frozenset({
    'srt',
    'subrip',
    'ass',
    'ssa',
    'mov_text',
    'webvtt',
    'vtt',
    'tx3g',
})


def _parse_extra_params(extra: str) -> dict[str, str]:
    extras: dict[str, str] = {}
    for value in extra.split('&'):
        key, separator, item = value.partition('=')
        if separator:
            extras[key] = unquote(item)
    return extras


def _subtitle_lang(stream: dict) -> str:
    code = (
        stream.get('languageCode')
        or stream.get('languageTag')
        or stream.get('language')
        or 'und'
    )
    return str(code).strip().lower() or 'und'


def _extract_part_subtitles(
    media_items: list[PlexMediaMeta],
    download_prefix: str,
    requested_filename: str | None,
) -> list[StremioSubtitle]:
    requested_stem = (
        os.path.splitext(os.path.basename(requested_filename))[0].casefold()
        if requested_filename
        else None
    )
    requested_base = (
        os.path.basename(requested_filename).casefold()
        if requested_filename
        else None
    )

    matched: list[StremioSubtitle] = []
    unmatched: list[StremioSubtitle] = []
    seen_ids: set[str] = set()

    for meta in media_items:
        for media_entry in meta.media:
            for part in media_entry.get('Part', []):
                part_file = part.get('file') or ''
                part_basename = os.path.basename(part_file)
                release_name = os.path.splitext(part_basename)[0] if part_basename else None
                is_exact_match = bool(
                    requested_base
                    and part_basename
                    and (
                        part_basename.casefold() == requested_base
                        or (release_name and release_name.casefold() == requested_stem)
                    )
                )

                for stream in part.get('Stream', []):
                    if stream.get('streamType') != 3:
                        continue
                    codec = str(stream.get('codec') or '').strip().casefold()
                    if codec not in TEXT_SUBTITLE_CODECS:
                        continue
                    if not stream.get('key'):
                        continue

                    stream_id = str(stream.get('id') or '').strip()
                    if not stream_id.isdigit() or stream_id in seen_ids:
                        continue
                    seen_ids.add(stream_id)

                    lang = _subtitle_lang(stream)
                    subtitle_filename = (
                        f'{release_name}.{lang}.srt' if release_name else f'{stream_id}.{lang}.srt'
                    )
                    entry = StremioSubtitle(
                        id=f'plex-{stream_id}',
                        lang=lang,
                        url=f'{download_prefix}/{stream_id}.srt',
                        movie_release_name=release_name,
                        subtitle_file_name=subtitle_filename,
                        m='h' if is_exact_match else None,
                    )
                    if is_exact_match:
                        matched.append(entry)
                    else:
                        unmatched.append(entry)

    return matched + unmatched


@router.get('/{session_id}/subtitles/download/{stream_id}.srt')
@router.get('/{installation_id}/{base64_cfg}/subtitles/download/{stream_id}.srt')
async def download_subtitle(
    http: Annotated[ClientSession, Depends(get_http_client)],
    configuration: Annotated[AddonConfiguration, Depends(get_addon_configuration)],
    stream_id: str,
) -> Response:
    if configuration is None or not stream_id.isdigit():
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND)

    upstream_url = (
        configuration.streaming_url
        / f'library/streams/{stream_id}.srt'
        % {'encoding': 'utf-8', 'X-Plex-Token': configuration.access_token}
    )
    try:
        async with http.get(str(upstream_url)) as upstream:
            if upstream.status != status.HTTP_200_OK:
                raise HTTPException(
                    status_code=status.HTTP_404_NOT_FOUND
                    if upstream.status in (404, 501)
                    else status.HTTP_502_BAD_GATEWAY,
                )
            body = await upstream.read()
    except ClientError as exc:
        raise HTTPException(status_code=status.HTTP_502_BAD_GATEWAY) from exc

    return Response(
        content=body,
        media_type='application/x-subrip; charset=utf-8',
        headers={
            'Access-Control-Allow-Origin': '*',
            'Cache-Control': 'public, max-age=86400',
        },
    )


@router.get(
    '/{session_id}/subtitles/{stremio_type}/{media_id}.json',
    response_model_exclude_none=True,
)
@router.get(
    '/{session_id}/subtitles/{stremio_type}/{media_id}/{extra:path}.json',
    response_model_exclude_none=True,
)
@router.get(
    '/{installation_id}/{base64_cfg}/subtitles/{stremio_type}/{media_id}.json',
    response_model_exclude_none=True,
)
@router.get(
    '/{installation_id}/{base64_cfg}/subtitles/{stremio_type}/{media_id}/{extra:path}.json',
    response_model_exclude_none=True,
)
async def get_subtitles(
    request: Request,
    http: Annotated[ClientSession, Depends(get_http_client)],
    cache: Annotated[Redis, Depends(get_cache)],
    configuration: Annotated[AddonConfiguration, Depends(get_addon_configuration)],
    stremio_type: StremioMediaType,
    media_id: str,
    extra: str = '',
) -> StremioSubtitlesResponse:
    if configuration is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND)

    extras = _parse_extra_params(extra) if extra else {}
    namespace = configuration_cache_namespace(configuration)
    media = await _resolve_stream_media(
        http=http,
        cache=cache,
        configuration=configuration,
        namespace=namespace,
        stremio_type=stremio_type,
        media_id=media_id,
    )
    if not media:
        return StremioSubtitlesResponse(subtitles=[])

    config_path = request.url.path.split('/subtitles/')[0]
    download_prefix = f'{_public_base_url(request)}{config_path}/subtitles/download'
    subtitles = _extract_part_subtitles(
        media_items=media,
        download_prefix=download_prefix,
        requested_filename=extras.get('filename'),
    )
    return StremioSubtitlesResponse(subtitles=subtitles)
