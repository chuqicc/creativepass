"""Download games, find passes and make clips."""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def _model(args):
    from passread.api import PassModel, load_pretrained
    if getattr(args, "model", None):
        return PassModel.load(args.model)
    if getattr(args, "pretrained", None):
        return load_pretrained(args.pretrained)
    return None


def _download(args):
    from passread import download
    from passread.loaders import set_data_dir
    set_data_dir(args.to)
    download.main()


def _outcome(r) -> str:
    if r.assist:
        return "Assist: the pass led to a made shot."
    if r.shot:
        return "Shot within 2 seconds of the catch."
    return f"No quick shot. {r.chance_pts:g} points on this chance."


def _ids(pid, r) -> str:
    """Format game and player IDs for the clip."""
    def who(role):
        pid_ = r.get(f"{role}_id")
        tag = f" (player {int(pid_)})" if pd.notna(pid_) else ""
        return f"#{r[f'{role}_jersey']} {r[f'{role}_name']}{tag}"
    gid = r.get("game_id", pid.split("-")[1])
    return f"game {int(gid)}  ·  {pid}  ·  {r.team} attacking\n{who('passer')}  →  {who('receiver')}"


def _animate_clips(data, clips, top, out_dir, fmt, speed, model=None, options=None):
    """Animate the first few passes in the list."""
    import passread as pr
    clips = clips.head(top)
    if len(clips) == 0:
        return
    if model is None:
        model = pr.fit(data)
    for n, (pid, r) in enumerate(clips.iterrows(), 1):
        path = pr.animate_pass(
            pid, Path(out_dir) / f"{n:02d}_{pid}", fmt=fmt, speed=speed, options=options, model=model,
            headline=f"{r.game}  ·  Q{r.period} {r.game_clock}",
            info=_ids(pid, r),
            heading=f"#{r.passer_jersey} to #{r.receiver_jersey}: the model gave it {r.p_true:.0%}",
            note=_outcome(r))
        print(f"wrote {path}")


def _find(args):
    import passread as pr
    passes, options = pr.score(args.data, model=_model(args), options=True)
    clips = pr.find(passes, p_max=args.p_max, gain_min=args.gain_min)
    if args.all:
        passes.to_csv(Path(args.out).with_name(Path(args.out).stem + "_all_passes.csv"))
    clips.to_csv(args.out)
    print(f"{len(passes)} passes, {int(passes.unexpected.sum())} unexpected (under {args.p_max:.0%}), "
          f"{len(clips)} creative (unexpected and dangerous) -> {args.out}")
    with pd.option_context("display.width", 160, "display.max_columns", 20):
        print(clips.head(10)[["game", "period", "game_clock", "passer_name", "receiver_name", "p_true", "gain"]]
              .round(3).to_string())
    if args.animate:
        _animate_clips(args.data, clips, args.animate, args.anim_dir, args.format, args.speed, _model(args), options)


def _plot(args):
    import passread as pr
    from passread.loaders import set_data_dir
    set_data_dir(args.data)
    clips = pd.read_csv(args.clips, index_col=0).head(args.top)
    out = Path(args.out)
    for n, (pid, r) in enumerate(clips.iterrows(), 1):
        title = f"P{r.period} {r.game_clock}: #{r.passer_jersey} to #{r.receiver_jersey}, model gave it {r.p_true:.0%}"
        fig = pr.plot_pass(pid, values=True, title=title, caption=f"{r.game}. {pid}. Arrow width = model probability; "
                           "blue = the real pass; shot = chance of a shot within 2 s if he gets it.")
        path = pr.viz.save(fig, out / f"{n:02d}_{pid}.png")
        print(f"wrote {path}")


def _animate(args):
    import passread as pr
    from passread.loaders import set_data_dir
    set_data_dir(args.data)
    if args.read and args.missed:
        path = pr.animate_pair(args.read, args.missed, args.out, speed=args.speed, model=_model(args))
        print(f"wrote {path}")
        return
    if not args.clips:
        raise SystemExit("give --clips (a clip list from passread find), or --read and --missed for a pair")
    clips = pd.read_csv(args.clips, index_col=0, dtype={"passer_jersey": str, "receiver_jersey": str})
    _, options = pr.score(args.data, model=_model(args), options=True)
    _animate_clips(args.data, clips, args.top, args.out, args.format, args.speed, _model(args), options)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="passread", description="Read basketball passes and find the creative ones: "
                                 "unexpected + dangerous (SkillCorner tracking + dynamic events).")
    sub = ap.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("download", help="download the SkillCorner ACB open data (about 420 MB)")
    s.add_argument("--to", default="data")
    s.set_defaults(fn=_download)

    s = sub.add_parser("find", help="score every pass and write the creative ones (unexpected + dangerous) as a clip list")
    s.add_argument("--data", default="data", help="folder with matches/<id>/ (SkillCorner layout)")
    s.add_argument("--pretrained", help="use a bundled model, e.g. acb-2025-26 (default: leave one game out)")
    s.add_argument("--model", help="use a model saved with PassModel.save")
    s.add_argument("--out", default="clips.csv")
    s.add_argument("--p-max", type=float, default=0.15, help="unexpected = model gave the real pass under this")
    s.add_argument("--gain-min", type=float, default=0.0, help="dangerous = shot chance beats the expected pass by this")
    s.add_argument("--all", action="store_true", help="also write every scored pass")
    s.add_argument("--animate", type=int, default=10, help="tracking animations of the top N clips (0 = none)")
    s.add_argument("--anim-dir", default="clips", help="folder for the animations")
    s.add_argument("--format", default="auto", choices=["auto", "mp4", "gif"], help="auto = mp4 if ffmpeg, else gif")
    s.add_argument("--speed", type=float, default=0.6, help="playback speed (< 1 = slow motion)")
    s.set_defaults(fn=_find)

    s = sub.add_parser("plot", help="one picture per pass of a clip list")
    s.add_argument("--data", default="data")
    s.add_argument("--clips", default="clips.csv")
    s.add_argument("--top", type=int, default=10)
    s.add_argument("--out", default="clips")
    s.set_defaults(fn=_plot)

    s = sub.add_parser("animate", help="tracking animations of a clip list, or two passes side by side")
    s.add_argument("--data", default="data")
    s.add_argument("--clips", help="clip list from passread find: one animation per pass")
    s.add_argument("--top", type=int, default=10)
    s.add_argument("--format", default="auto", choices=["auto", "mp4", "gif"], help="auto = mp4 if ffmpeg, else gif")
    s.add_argument("--read", help="pair mode: passId of a pass the model read")
    s.add_argument("--missed", help="pair mode: passId of a pass it did not expect")
    s.add_argument("--out", default="clips", help="folder for clip animations, or the file for a pair")
    s.add_argument("--speed", type=float, default=0.6)
    s.add_argument("--pretrained")
    s.add_argument("--model")
    s.set_defaults(fn=_animate)

    args = ap.parse_args(argv)
    args.fn(args)


if __name__ == "__main__":
    main()
