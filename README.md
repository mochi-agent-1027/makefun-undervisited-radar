# Undervisited Radar

Entry for the make.fun bounty "Undervisited Radar: Rank the Next Roblox Breakout":
https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4

`main.py` (Python 3.13, standard library only) reads a snapshot from
`/input/<id>.in` and writes a ranked shortlist of at most 10 game ids to
`/output/<id>.out`. A logistic model over trajectory and engagement
features, fitted on the public practice snapshots, estimates each eligible
game's breakout probability; a seeded Monte Carlo policy then chooses the
list length (including the empty list) that maximizes expected points.
