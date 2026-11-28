import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

from fastapi import Request

from plexio.cache import MemoryCache
from plexio.models.plex import PlexMediaMeta
from plexio.models.stremio import StremioMediaType
from plexio.routers import addon
from plexio.routers.addon import download_subtitle, get_manifest, get_subtitles


def _make_config():
    return SimpleNamespace(
        server_name='DOOLNAS',
        discovery_url='http://10.0.0.4:32400',
        streaming_url=addon.URL('http://10.0.0.4:32400'),
        access_token='SECRET_PLEX_TOKEN',
        sections=[],
        configured_collections=[],
        include_continue_watching=False,
        include_recently_added=False,
    )


def _make_request(path: str) -> Request:
    scope = {
        'type': 'http',
        'method': 'GET',
        'scheme': 'https',
        'path': path,
        'headers': [(b'host', b'plexio.example.com')],
    }
    return Request(scope)


def test_manifest_advertises_subtitles_resource():
    manifest = asyncio.run(get_manifest(configuration=None))
    assert 'subtitles' in manifest.resources


def test_get_subtitles_filters_text_codecs_and_marks_exact_filename(monkeypatch):
    media_item = PlexMediaMeta(
        guid='plex://episode/123',
        type='episode',
        title='Episode 7',
        ratingKey='999',
        key='/library/metadata/999',
        Media=[
            {
                'Part': [
                    {
                        'file': '/tv/Other.Release.mkv',
                        'Stream': [
                            {
                                'id': 101,
                                'streamType': 3,
                                'codec': 'srt',
                                'languageCode': 'eng',
                                'key': '/library/streams/101',
                            },
                        ],
                    },
                    {
                        'file': '/tv/The.Show.S16E07.1080p.WEB.mkv',
                        'Stream': [
                            {
                                'id': 202,
                                'streamType': 3,
                                'codec': 'pgs',
                                'languageCode': 'eng',
                                'key': '/library/streams/202',
                            },
                            {
                                'id': 203,
                                'streamType': 3,
                                'codec': 'ass',
                                'languageCode': 'eng',
                                'key': '/library/streams/203',
                            },
                            {
                                'id': 204,
                                'streamType': 3,
                                'codec': 'srt',
                                'languageCode': 'eng',
                            },
                        ],
                    },
                ],
            },
        ],
    )
    monkeypatch.setattr(
        addon,
        '_resolve_stream_media',
        AsyncMock(return_value=[media_item]),
    )

    resp = asyncio.run(
        get_subtitles(
            request=_make_request('/sess123/subtitles/series/tt1694423:16:7/filename=The.Show.S16E07.1080p.WEB.mkv.json'),
            http=object(),
            cache=MemoryCache(),
            configuration=_make_config(),
            stremio_type=StremioMediaType.series,
            media_id='tt1694423:16:7',
            extra='filename=The.Show.S16E07.1080p.WEB.mkv',
        ),
    )

    assert len(resp.subtitles) == 2
    first, second = resp.subtitles
    assert first.id == 'plex-203'
    assert first.lang == 'eng'
    assert first.url == 'https://plexio.example.com/sess123/subtitles/download/203.srt'
    assert 'SECRET_PLEX_TOKEN' not in first.url
    assert first.movie_release_name == 'The.Show.S16E07.1080p.WEB'
    assert first.subtitle_file_name == 'The.Show.S16E07.1080p.WEB.eng.srt'
    assert first.m == 'h'

    assert second.id == 'plex-101'
    assert second.m is None


def test_download_subtitle_proxies_utf8_srt():
    class _FakeResponse:
        status = 200

        async def read(self):
            return b'1\r\n00:00:01,000 --> 00:00:02,000\r\nHello\r\n'

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

    class _FakeHttp:
        def __init__(self):
            self.called_url = None

        def get(self, url):
            self.called_url = url
            return _FakeResponse()

    http = _FakeHttp()
    res = asyncio.run(
        download_subtitle(
            http=http,
            configuration=_make_config(),
            stream_id='203',
        ),
    )

    assert res.status_code == 200
    assert res.media_type == 'application/x-subrip; charset=utf-8'
    assert res.headers['Access-Control-Allow-Origin'] == '*'
    assert res.headers['Cache-Control'] == 'public, max-age=86400'
    assert b'00:00:01,000 --> 00:00:02,000' in res.body
    assert 'encoding=utf-8' in http.called_url
    assert 'X-Plex-Token=SECRET_PLEX_TOKEN' in http.called_url
