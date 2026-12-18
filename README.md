# Finding Creative Passes in the ACB

A pass can break through a defense and leave a teammate wide open. If he misses, the passer gets no assist. How can we find those plays when we review a game?

I built `passread` to look for passes that are both **unexpected** and **dangerous**. In ten ACB games, it picked out **150 of 2,860** completed half-court passes for a closer look.

Watch #10 Francisco Alonso. Who would you pass to?

![Alonso passes to Aranitovic for a basket. The arrows show the model’s estimates for each receiver.](figures/clip_top1_creative_pass.gif)

*The model gave #17 Aleksandar Aranitovic just a 2.1% chance of receiving the ball. Alonso found him for two points.*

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

I call a pass dangerous when gain is positive. In the play above, the model estimated an 87.9% chance of a quick shot if Aranitovic received the ball, against a weighted average of 5.5%. The pass would still make the list if he missed.

## What happened next?

**21.3% of the 150 shortlisted passes were assists, compared with 8.3% of the other 2,710.** I didn’t use assists to select the clips.

The team shot within two seconds after 50.7% of shortlisted passes and 21.5% of the rest. Even among the 225 unexpected passes, the 75 with no positive gain led to a quick shot only 33.3% of the time.

Quick shots were the model’s target, so some difference is expected. The adjusted odds ratio was 2.8 (95% game-bootstrap interval 2.1–4.0). Scoring chances containing shortlisted passes averaged 1.01 points, counting each shortlisted pass once.

**Limitation.** The model uses tracking data up to the moment of release. A quick shot does not necessarily mean a good scoring opportunity. With only ten games, more data is needed to evaluate individual players’ passing creativity.

## Quick start

Use Python 3.11

```bash
python -m pip install git+https://github.com/chuqicc/creativepass
passread download --to data/
passread find --data data/ --out clips.csv --animate 0
passread animate --data data/ --clips clips.csv --top 10
```

The download command fetches about 420 MB of [SkillCorner ACB open data](https://github.com/SkillCorner/opendata-basketball) into a local `data/` folder. Competition data are excluded from this repository. If you already have the files, point `--data` at the folder containing `matches.json` and `matches/`.

Open `clips.csv` for the game, period and clock, sorted by gain. The last command is optional. It creates tracking animations in `clips/` (MP4 with ffmpeg, otherwise GIF). Coaches can jump to those moments in their own footage. Analysts can reuse the receiver model and try another definition of value.

## Reproduce the study

I tested this on macOS with Python 3.11.8. If you use Anaconda, replace `python3.11` below with the path to your Python 3.11 interpreter (in my case, `~/anaconda3/bin/python`).

```bash
git clone https://github.com/chuqicc/creativepass.git
cd creativepass

# Create a virtual environment
python3.11 -m venv .venv
source .venv/bin/activate
python --version

# Install the pinned dependencies and passread
python -m pip install -r requirements.txt
python -m pip install -e ".[dev]" -c requirements.txt

# Download the games and run the unit tests
passread download --to data/
python -m pytest

# Find creative passes without rendering animations
passread find --data data/ --out clips.csv --animate 0

# Reproduce the analysis and video examples
python -m analysis.controls
python -m analysis.trust
python -m analysis.race
python -m analysis.figs
```

All six unit tests should pass. Of **2,860 completed half-court passes**, the model should flag **225 as unexpected** and write **150 creative passes** to `clips.csv`.

Code is released under the [MIT license](LICENSE.md). Data provided by SkillCorner.

## Reference

Spearman, William, et al. "[Physics-Based Modeling of Pass Probabilities in Soccer](https://static.hudl.com/craft/downloads/SSAC17-Physics-Based-Modeling-of-Pass-Probabilities-in-Soccer.pdf)." *Proceedings of the 11th MIT Sloan Sports Analytics Conference*, vol. 1, 2017.
