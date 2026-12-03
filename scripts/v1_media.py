"""Create web previews and the v1 montage from real recorded runs."""
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import imageio_ffmpeg

from v1_release import ROOT, sha


FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()
MEDIA = ROOT / "media/videos/final"
CLIPS = (
    ("swing_up", "Final-Video-01", 0, 8, "Autonomous swing-up"),
    ("balance", "Final-Video-01", 3, 6, "Dynamic capture and balance"),
    ("forward_reverse", "Final-Video-01", 0, 8, "Forward and reverse | two excerpts"),
    ("differential_turning", "Final-Video-03", 10, 9, "Differential steering"),
    ("complex_terrain", "Final-Video-04", 14, 9, "Mixed terrain"),
    ("asymmetric_terrain", "Final-Video-05", 14, 9, "Asymmetric terrain"),
    ("active_landing", "Final-Video-08", 5, 8, "Active landing"),
    ("interactive_studio", "Final-Interactive-Complete", 39, 9, "Interactive control studio"),
)


def ffmpeg(*args):
    subprocess.run([FFMPEG, "-hide_banner", "-loglevel", "error", "-y", *map(str, args)], check=True)


def concatenate(segments, output, directory):
    listing = directory / "segments.txt"
    listing.write_text("".join(f"file '{p.as_posix()}'\n" for p in segments), encoding="utf-8")
    ffmpeg("-f", "concat", "-safe", 0, "-i", listing, "-c", "copy", "-movflags", "+faststart", output)


def main():
    previews = ROOT / "media/previews"
    previews.mkdir(exist_ok=True)
    records = []
    with TemporaryDirectory() as directory:
        scratch = Path(directory)
        segments = []
        identification = ROOT / "results/phase12_4_3/figures/horizons.png"
        for index, (name, source, start, seconds, label) in enumerate(CLIPS):
            video = MEDIA / f"{source}.mp4"
            drive_excerpts = None
            if name == "forward_reverse":
                drive_excerpts = [8.72,43.16]
                pieces = []
                for j, point in enumerate(drive_excerpts):
                    part = scratch / f"drive-{j}.mp4"
                    ffmpeg("-ss",point,"-i",video,"-t",4,"-c:v","libx264","-pix_fmt","yuv420p",part)
                    pieces.append(part)
                video = scratch / "signed-drive.mp4"
                concatenate(pieces,video,scratch)
            frames, duration = imageio_ffmpeg.count_frames_and_secs(str(video))
            start = max(0, min(start, duration - seconds))
            target = previews / f"{name}.gif"
            vf = "fps=10,scale=440:-2:flags=lanczos,split[a][b];[a]palettegen[p];[b][p]paletteuse"
            ffmpeg("-ss", start, "-i", video, "-t", seconds, "-filter_complex_threads", 1,
                   "-filter_complex", vf, "-loop", 0, target)
            segment = scratch / f"{index}.mp4"
            font = Path("C:/Windows/Fonts/arial.ttf")
            label_file = scratch / "label.txt"
            label_file.write_text(f"{label}   |   Research simulation montage", encoding="utf-8")
            draw = f"drawtext=fontfile='{font.as_posix().replace(':',chr(92)+':')}':textfile='{label_file.as_posix().replace(':',chr(92)+':')}':fontsize=22:fontcolor=white:x=22:y=h-th-16:box=1:boxcolor=black@0.7:boxborderw=6"
            vf = f"fps=25,scale=960:540:force_original_aspect_ratio=decrease,pad=960:540:(ow-iw)/2:(oh-ih)/2,setsar=1,{draw}"
            ffmpeg("-ss", start, "-i", video, "-t", seconds, "-an", "-vf", vf,
                   "-c:v", "libx264", "-pix_fmt", "yuv420p", "-threads", 2, segment)
            segments.append(segment)
            if index == 0:
                ident_video = scratch / "identified.mp4"
                label_file.write_text("Learned actuator identification | Historical measured prediction errors", encoding="utf-8")
                ffmpeg("-loop",1,"-framerate",25,"-i",identification,"-t",6,"-an","-vf",vf,
                       "-c:v","libx264","-pix_fmt","yuv420p","-threads",2,ident_video)
                segments.insert(0,ident_video)
            records.append(dict(preview=target.relative_to(ROOT).as_posix(), source=(MEDIA / f"{source}.mp4").relative_to(ROOT).as_posix(),
                                excerpt_starts=drive_excerpts,
                                starts_at=start, duration=seconds, sha256=sha(target)))
        output = MEDIA / "Wheelie_Robot_RL_Final_Showcase.mp4"
        concatenate(segments,output,scratch)
    frames, seconds = imageio_ffmpeg.count_frames_and_secs(str(output))
    (previews / "manifest.json").write_text(json.dumps({"clips": records, "montage": output.name, "frames": frames,
        "duration": seconds, "sha256": sha(output), "different_episodes": True,
        "actuator_figure": identification.relative_to(ROOT).as_posix()}, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
