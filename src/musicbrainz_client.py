# Music brainz scraping
# Dylan Nguyen

import time
import requests

class MusicBrainzClient:
    BASE_URL = "https://musicbrainz.org/ws/2"

    RETRY_STATUS_CODES = {429, 500, 502, 503, 504}

    def __init__(self, request_interval=3, max_attempts=4, timeout=30):
        self.request_interval = request_interval
        self.max_attempts = max_attempts
        self.timeout = timeout

        self.session = requests.Session()

        self.session.headers.update({
            "User-Agent": (
                "MusicDNA/1.0 "
                "(https://github.com/dylannguyen2006/"
                "music-dna-analysis)")})

        self.last_request_time = 0

    def _wait_for_rate_limit(self):
        elapsed = time.monotonic() - self.last_request_time

        remaining = self.request_interval - elapsed

        if remaining > 0:
            time.sleep(remaining)

    def _request(self, endpoint, params=None):
        url = f"{self.BASE_URL}/{endpoint}"

        params = dict(params or {})
        params["fmt"] = "json"

        for attempt in range(self.max_attempts):
            self._wait_for_rate_limit()
            self.last_request_time = time.monotonic()

            try:
                response = self.session.get(
                    url,
                    params=params,
                    timeout=self.timeout)

            except requests.RequestException:
                if attempt == self.max_attempts - 1:
                    raise

                time.sleep(5 * (2 ** attempt))
                continue

            if response.ok:
                return response.json()

            if response.status_code not in self.RETRY_STATUS_CODES:
                response.raise_for_status()

            if attempt == self.max_attempts - 1:
                response.raise_for_status()

            wait = 5 * (2 ** attempt)

            retry_after = response.headers.get("Retry-After")

            if retry_after and retry_after.isdigit():
                wait = max(wait, int(retry_after))

            print(
                f"HTTP {response.status_code}. "
                f"Retrying in {wait} seconds..."
            )

            time.sleep(wait)

        raise RuntimeError("MusicBrainz request failed.")

    def search_artist(self, artist_name, limit=5):
        data = self._request(
            "artist",
            {
                "query": f'artist:"{artist_name}"',
                "limit": limit
            }
        )

        return data.get("artists", [])

    def get_artist(self, artist_id):
        return self._request(
            f"artist/{artist_id}"
        )

    def get_recordings(
        self,
        artist_id,
        limit=100,
        offset=0
    ):
        return self._request(
            "recording",
            {
                "artist": artist_id,
                "limit": limit,
                "offset": offset
            }
        )

    def get_all_recordings(self, artist_id):
        recordings = []
        offset = 0
        limit = 100

        while True:
            data = self.get_recordings(
                artist_id,
                limit=limit,
                offset=offset
            )

            batch = data.get("recordings", [])
            total = data.get("recording-count", 0)

            if not batch:
                break

            recordings.extend(batch)
            offset += len(batch)

            print(
                f"Collected {len(recordings)}/{total} recordings"
            )

            if offset >= total:
                break

        unique_recordings = {
            recording["id"]: recording
            for recording in recordings
        }

        return list(unique_recordings.values())

    def close(self):
        self.session.close()


if __name__ == "__main__":
    client = MusicBrainzClient()

    try:
        print("--- MUSICBRAINZ CLIENT TEST ---")

        artists = client.search_artist("RPT MCK")

        for artist in artists:
            print(
                artist.get("name"),
                artist.get("id"),
                artist.get("score")
            )

        artist_id = "a0bf586e-570b-4057-ac6b-ba383fa7ef50"

        recordings = client.get_all_recordings(artist_id)

        print("\nTotal unique recording IDs:", len(recordings))

        print("\n--- SAMPLE RECORDINGS ---")

        for recording in recordings[:10]:
            print(
                recording.get("title"),
                recording.get("length")
            )

    finally:
        client.close()
