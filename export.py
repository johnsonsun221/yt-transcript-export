import os
import re
import tempfile
import time
import yt_dlp
from youtube_transcript_api import YouTubeTranscriptApi
from youtube_transcript_api._errors import (
    TranscriptsDisabled,
    NoTranscriptFound,
    VideoUnavailable,
    IpBlocked,
)

# === 設定區（改這裡）===
CHANNEL_URL = "https://www.youtube.com/@FroggyChiu/videos"
OUTPUT_DIR = "transcripts"
LANGUAGES = ["zh-TW", "zh-Hant", "zh", "en"]   # 字幕優先順序
WHISPER_MODEL = "mlx-community/whisper-large-v3-mlx"  # 首次執行會自動下載 ~1.5GB
# ========================

os.makedirs(OUTPUT_DIR, exist_ok=True)


def sanitize_title(title):
    return re.sub(r'[\\/*?:"<>|]', "_", title)[:80]


def get_video_list(channel_url):
    opts = {
        "extract_flat": True,
        "quiet": True,
        "skip_download": True
    }
    with yt_dlp.YoutubeDL(opts) as ydl:
        info = ydl.extract_info(channel_url, download=False)
    return info.get("entries", [])


def fetch_transcript(video_id):
    try:
        transcript_list = YouTubeTranscriptApi().list(video_id)
        try:
            transcript = transcript_list.find_manually_created_transcript(LANGUAGES)
        except NoTranscriptFound:
            transcript = transcript_list.find_generated_transcript(LANGUAGES)
        return transcript.fetch().to_raw_data()
    except (TranscriptsDisabled, NoTranscriptFound):
        return None
    except VideoUnavailable:
        return None
    except IpBlocked:
        print(f"    IP blocked by YouTube, waiting 60s...")
        time.sleep(60)
        return None
    except Exception as e:
        msg = str(e)
        if "members-only" in msg or "unplayable" in msg:
            print(f"    members-only or unplayable, skipped")
        else:
            print(f"    unexpected error: {msg[:100]}")
        return None


def download_audio(video_id):
    """下載音訊到暫存檔，回傳完整路徑"""
    tmp_dir = tempfile.mkdtemp()
    out_template = os.path.join(tmp_dir, "audio")
    opts = {
        "format": "bestaudio/best",
        "outtmpl": out_template,
        "postprocessors": [{
            "key": "FFmpegExtractAudio",
            "preferredcodec": "mp3",
        }],
        "quiet": True,
    }
    with yt_dlp.YoutubeDL(opts) as ydl:
        ydl.download([f"https://youtube.com/watch?v={video_id}"])
    return out_template + ".mp3"


def transcribe_with_whisper(video_id):
    """用 Whisper 轉錄，回傳與 YouTube transcript 相同格式的 list"""
    import mlx_whisper
    audio_path = None
    try:
        print("    downloading audio for Whisper...")
        audio_path = download_audio(video_id)
        print("    transcribing...")
        result = mlx_whisper.transcribe(
            audio_path,
            path_or_hf_repo=WHISPER_MODEL,
            language="zh",
        )
        return [
            {
                "start": seg["start"],
                "text": seg["text"].strip(),
                "duration": seg["end"] - seg["start"],
            }
            for seg in result["segments"]
            if seg["text"].strip()
        ]
    except Exception as e:
        print(f"    whisper error: {e}")
        return None
    finally:
        if audio_path and os.path.exists(audio_path):
            os.remove(audio_path)
            os.rmdir(os.path.dirname(audio_path))


def save_transcript(video_id, title, transcript):
    lines = [
        f"[{int(entry['start'])}s] {entry['text']}"
        for entry in transcript
    ]
    header = (
        f"video_id: {video_id}\n"
        f"title: {title}\n"
        f"url: https://youtube.com/watch?v={video_id}\n"
        f"---\n"
    )
    safe_title = sanitize_title(title)
    filename = f"{video_id}_{safe_title}.txt"
    filepath = os.path.join(OUTPUT_DIR, filename)
    with open(filepath, "w", encoding="utf-8") as f:
        f.write(header + "\n".join(lines))


def already_exists(video_id):
    for f in os.listdir(OUTPUT_DIR):
        if f.startswith(video_id + "_"):
            return True
    return False


def main(limit=None):
    print(f"fetching video list from {CHANNEL_URL}")
    videos = get_video_list(CHANNEL_URL)
    if limit:
        videos = videos[:limit]
    total = len(videos)
    print(f"found {total} videos\n")

    stats = {"ok": 0, "skip_existing": 0, "no_transcript": 0, "error": 0}

    for i, v in enumerate(videos, 1):
        video_id = v.get("id")
        title = v.get("title", "untitled")
        prefix = f"[{i}/{total}]"

        if not video_id:
            print(f"{prefix} skip (no video_id)")
            stats["error"] += 1
            continue

        if already_exists(video_id):
            print(f"{prefix} skip (already exists): {title}")
            stats["skip_existing"] += 1
            continue

        print(f"{prefix} {title}")

        transcript = fetch_transcript(video_id)

        if not transcript:
            print(f"    no transcript available")
            stats["no_transcript"] += 1
            continue

        save_transcript(video_id, title, transcript)
        print(f"    saved ({len(transcript)} lines)")
        stats["ok"] += 1
        time.sleep(2)

    print("\n=== summary ===")
    print(f"  saved:         {stats['ok']}")
    print(f"  skip existing: {stats['skip_existing']}")
    print(f"  no transcript: {stats['no_transcript']}")
    print(f"  errors:        {stats['error']}")


if __name__ == "__main__":
    main(limit=3)  # 測試完改成 main() 跑全部
