# Finding Creative Passes in the ACB

A pass can break through a defense and leave a teammate wide open. If he misses, the passer gets no assist. How can we find those plays when we review a game?

I built `passread` to look for passes that are both **unexpected** and **dangerous**. In ten ACB games, it picked out **150 of 2,860** completed half-court passes for a closer look.

## How I read a pass

![Two models estimate who gets the ball and how likely the team is to shoot. The filter keeps unexpected passes with positive gain.](figures/fig_roadmap.png)

**Who gets the ball?** Across all 4,786 passes in these games, 96.7% were completed. The median completed pass took just 0.32 seconds. I was more interested in which teammate the passer would choose.

For each completed live-ball half-court pass that met the tracking quality checks, I gave the passer four options. A conditional logit estimates each teammate’s probability of receiving the ball. Seven features describe position and movement. Two more ask whether a defender can reach the passing lane or the receiver before the ball arrives. I adapted this idea from Spearman et al. (2017), using completed passes and 59 stolen or lost passes to fit the interception model.

I left out one game at a time when fitting the models. The first choice matched the receiver **75.7%** of the time. Picking the nearest teammate got **48.1%** and random guessing would give 25%. Ball flight and running speed constants were estimated across the sample. The second model also uses season shooting averages.

**Unexpected.** I used 15% as an adjustable cutoff for film review (`--p-max`). Across the 6,855 options below that cutoff, the average predicted probability was 3.26% and the observed selection rate was 3.28%. The 225 passes to these teammates went on to the next check.

**Dangerous.** If this teammate receives the ball, how likely is the team to shoot within two seconds of the catch? I trained a logistic regression on actual receivers and estimated this probability, V, for all four options. I compared the chosen teammate with the average over the four options, weighted by their receiving probabilities.

$$
\mathrm{Gain} = V_{\mathrm{receiver}} - \sum_{i=1}^{4} p_i V_i
$$

I call a pass dangerous when gain is positive. For example, the corner pass in the video had a receiving probability of 6.1%. Its estimated team shot probability was 40.6%, compared with a weighted average of 13.5%. It would still make the list if the shooter missed.

## What happened next?

| Pass | Passes | Team shot within 2 s | Assist | Points per chance |
|---|---:|---:|---:|---:|
| Expected, not dangerous | 1,730 | 12% | 4% | 0.85 |
| Expected, dangerous | 905 | 40% | 17% | 0.95 |
| Unexpected, not dangerous | 75 | 33% | 12% | 0.93 |
| **Unexpected and dangerous** | **150** | **51%** | **21%** | **1.01** |

Each pass counts once. Several passes can share the same scoring chance and its points.

**21.3% of shortlisted passes were assists, compared with 8.3% of the rest** (32/150 vs. 226/2,710). Assists were not used to select passes. Quick shots were the model’s target, so their higher rate is less surprising. The adjusted odds ratio for a quick shot was 2.8 (95% game-bootstrap interval 2.1–4.0). These are associations.

**Limits.** This is retrospective video analysis. Positions and velocities are estimated 0.2 seconds before release using a centred smoothing window that extends to release. Some event context also runs up to release. A quick shot need not be a good shot. With only ten games, I would review the clips before drawing conclusions about the 84 passers who made the list.

## Quick start

Use Python 3.11 and Git. Run these commands in the same folder.

```bash
python -m pip install git+https://github.com/chuqicc/creativepass
passread download --to data/
passread find --data data/ --out clips.csv --animate 0
passread animate --data data/ --clips clips.csv --top 10
```

The download command fetches about 420 MB of [SkillCorner ACB open data](https://github.com/SkillCorner/opendata-basketball) into a local `data/` folder. Competition data are excluded from this repository. If you already have the files, point `--data` at the folder containing `matches.json` and `matches/`.

Open `clips.csv` for the game, period and clock, sorted by gain. The last command is optional. It creates tracking animations in `clips/` (MP4 with ffmpeg, otherwise GIF). Coaches can jump to those moments in their own footage. Analysts can reuse the receiver model and try another definition of value.

## Reproduce the study

From a fresh clone, use a separate Python 3.11 environment and the pinned scientific packages. Small numerical differences can change the shortlist when gain is close to zero.

```bash
git clone https://github.com/chuqicc/creativepass.git
cd creativepass
python -m pip install -r requirements.txt
python -m pip install -e ".[dev]" -c requirements.txt
passread download --to data/
python -m pytest
python -m analysis.controls
python -m analysis.trust
python -m analysis.race
python -m analysis.figs
python -m analysis.roadmap
```

The six unit tests run without game data. The last two commands recreate the video examples and workflow figure.

Code is released under the [MIT license](LICENSE.md). Data provided by SkillCorner.

Reference: W. Spearman, A. Basye, G. Dick, R. Hotovy and P. Pop. *Physics-Based Modeling of Pass Probabilities in Soccer.* MIT Sloan Sports Analytics Conference, 2017.
