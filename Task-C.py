import os, tempfile, uuid, yaml, json, subprocess
from pathlib import Path
from flask import Flask, request, send_file, abort, jsonify
from gtts import gTTS 
from moviepy.editor import VideoFileClip, CompositeVideoClip
import logging, shutil, sys, time
from contextlib import contextmanager

CFG = yaml.safe_load(open("config.yaml"))
app = Flask(__name__)


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler("track_c.log"),
        logging.StreamHandler(sys.stdout)
    ]
)
log = logging.getLogger(__name__)







def tts(text: str, wav_path: Path):
    # quick length guard: ~150 wpm ≈ 2.5 wps → 40 s ≈ 100 words
    if len(text.split()) > 100:
        text = " ".join(text.split()[:100])
    gTTS(text=text, lang='en').save(str(wav_path))

WAV2LIP_DIR = Path("Wav2Lip")               # git clone https://github.com/Rudrabha/Wav2Lip
CHECKPOINT = WAV2LIP_DIR / "checkpoints" / "wav2lip_gan.pth"

def wav2lip(face: Path, audio: Path, out: Path):
    cmd = [
        sys.executable, str(WAV2LIP_DIR / "inference.py"),
        "--checkpoint_path", str(CHECKPOINT),
        "--face", str(face),
        "--audio", str(audio),
        "--outfile", str(out),
        "--pads", "0", "10", "0", "0"
    ]
    subprocess.run(cmd, check=True)



def validate_video(path: str, expected_fps=25, expected_sar="1:1"):
    """
    Abort on FPS or SAR mismatch.
    """
    cmd = [
        "ffprobe", "-v", "quiet", "-print_format", "json",
        "-show_streams", "-select_streams", "v:0", path
    ]
    out = subprocess.check_output(cmd, text=True)
    info = json.loads(out)["streams"][0]
    fps = eval(info["r_frame_rate"])          # '25/1' -> 25.0
    sar = info.get("sample_aspect_ratio", "1:1")

    if abs(fps - expected_fps) > 0.1:
        raise ValueError(f"{path}: FPS {fps} ≠ {expected_fps}")
    if sar != expected_sar:
        raise ValueError(f"{path}: SAR {sar} ≠ {expected_sar}")


# ------------------------------------------------------------------
# Flask route
# ------------------------------------------------------------------
@app.route("/video")
def generate_video():
    prompt = request.args.get("prompt", "").strip()
    if not prompt:
        abort(400, "Missing ?prompt=")

    with tempfile.TemporaryDirectory() as tmpdir:
        tmpdir = Path(tmpdir)

        # 1.  Ask LLM for continuous text
        import openai
        client = openai.OpenAI()
        words_per = int(CFG["segment"]["target_len"] * 2.5)  # rough wpm
        llm_resp = client.chat.completions.create(
            model="gpt-4.1-nano",
            messages=[{"role": "user",
                       "content": f"Write a smooth monologue about: {prompt}. "
                                  f"Aim for exactly {words_per*3} words split into 3 parts."}]
        )
        full_text = llm_resp.choices[0].message.content
        chunks = [" ".join(full_text.split()[i:i+words_per])
                  for i in range(0, len(full_text.split()), words_per)][:3]
        
    FACE_IMG  = Path("hirohito.jpg")
    OUT_MP4   = Path("vid1.mp4")
    with tempfile.TemporaryDirectory() as td:
            wav = Path(td) / "tmp.wav"
            tts(chunks[0], wav)
            wav2lip(FACE_IMG, wav, OUT_MP4)
    print("Done →", OUT_MP4)

        
    FACE_IMG  = Path("duce.jpg")
    OUT_MP4   = Path("vid2.mp4")
    with tempfile.TemporaryDirectory() as td:
            wav = Path(td) / "tmp.wav"
            tts(chunks[0], wav)
            wav2lip(FACE_IMG, wav, OUT_MP4)
    print("Done →", OUT_MP4)

    FACE_IMG  = Path("stalin.jpg")
    OUT_MP4   = Path("vid3.mp4")
    with tempfile.TemporaryDirectory() as td:
            wav = Path(td) / "tmp.wav"
            tts(chunks[0], wav)
            wav2lip(FACE_IMG, wav, OUT_MP4)
    print("Done →", OUT_MP4)


    # validate videos
    for vid in ["vid1.mp4", "vid2.mp4", "vid3.mp4"]:
        validate_video(vid, expected_fps=25, expected_sar="1:1")


    
    fade_d = CFG["segment"]["fade"]

    # Load clips
    clip1 = VideoFileClip("vid1.mp4")
    clip2 = VideoFileClip("vid2.mp4").fadein(fade_d)
    clip3 = VideoFileClip("vid3.mp4").fadein(fade_d)

    # Position clips so they overlap by fade_d seconds
    clip2 = clip2.set_start(clip1.duration - fade_d)
    clip3 = clip3.set_start(clip1.duration + clip2.duration - 2 * fade_d)

    # Combine all into one composite
    final = CompositeVideoClip([clip1, clip2, clip3], size=clip1.size)

    # Calculate total duration
    final.duration = clip1.duration + clip2.duration + clip3.duration - 2 * fade_d


    # Export video
    final.write_videofile("output.mp4", fps=25)
    validate_video("output.mp4", expected_fps=25, expected_sar="1:1")


    return send_file("output.mp4", as_attachment=True,
                         download_name="track_c.mp4")

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=CFG["server"]["port"], debug=True)