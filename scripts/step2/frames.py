"""Contact sheets of the rollout videos, to annotate the onset of the failures (docs/annotation_guide.md).

    python scripts/step2/frames.py --task BendPick                              # one frame per second of every rollout
    python scripts/step2/frames.py --task BendPick --only 0:3:0 --range 200 400 --every 20   # zoom on level:episode:attempt
"""

import argparse
from pathlib import Path

import av
from PIL import Image, ImageDraw

from track6.episodes import FPS, ROLLOUTS, results

WIDTH, COLUMNS = 320, 5


def sheet(video: Path, first: int, last: int | None, every: int, title: str) -> Image.Image:
    """Frames first, first + every, ... (and the last one), each labeled with its environment step and time."""
    tiles, frame = [], None
    with av.open(str(video)) as container:
        for t, f in enumerate(container.decode(video=0)):
            if last is not None and t > last:
                break
            frame = (t, f)
            if t >= first and (t - first) % every == 0:
                tiles.append((t, f.to_image()))
    if frame and (not tiles or tiles[-1][0] != frame[0]):
        tiles.append((frame[0], frame[1].to_image()))
    height = round(WIDTH * tiles[0][1].height / tiles[0][1].width)
    out = Image.new("RGB", (WIDTH * COLUMNS, 16 + height * ((len(tiles) + COLUMNS - 1) // COLUMNS)), "white")
    ImageDraw.Draw(out).text((4, 2), title, fill="black")
    for i, (t, image) in enumerate(tiles):
        x, y = WIDTH * (i % COLUMNS), 16 + height * (i // COLUMNS)
        out.paste(image.resize((WIDTH, height)), (x, y))
        draw = ImageDraw.Draw(out)
        draw.rectangle([x, y, x + 110, y + 13], fill="black")
        draw.text((x + 3, y + 1), f"step {t}  {t / FPS:.1f}s", fill="yellow")
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--task", required=True)
    parser.add_argument("--only", nargs="*", default=None, help="level:episode:attempt")
    parser.add_argument("--range", nargs=2, type=int, default=(0, None))
    parser.add_argument("--every", type=int, default=FPS, help="Steps between two frames (20 = one per call).")
    parser.add_argument("--domain", default="mujoco")
    parser.add_argument("--out", default="outputs/step2/sheets")
    args = parser.parse_args()
    table = results(args.domain)
    for row in table[table.task == args.task].itertuples():
        name = f"{row.level}:{row.episode}:{row.attempt}"
        if args.only and name not in args.only:
            continue
        video = ROLLOUTS / args.domain / args.task / "videos" / row.suite / f"task{row.level}" / "head" / f"state{row.episode}_attempt{row.attempt}.mp4"
        zoom = "" if tuple(args.range) == (0, None) else f"_{args.range[0]}-{args.range[1]}"
        path = Path(args.out) / args.task / f"{name.replace(':', '_')}{zoom}.png"
        path.parent.mkdir(parents=True, exist_ok=True)
        sheet(video, *args.range, args.every, f"{args.task} lv:ep:att {name}  success={row.success}  steps={row.steps}").save(path)
        print(path)


if __name__ == "__main__":
    main()
