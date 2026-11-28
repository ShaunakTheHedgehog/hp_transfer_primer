#!/usr/bin/env python3
"""PreToolUse guard for Bash: any command that talks to Della must be one of a few exact, reviewed forms.

Allowed (the whole command, nothing chained before or after):
  ssh -O check della-gpu | ssh -O exit della-gpu                 (local: is the shared connection up / close it)
  ssh della-gpu bash /scratch/gpfs/JWPILLOW/shaunak/hptp_primer/repo/slurm/della_do.sh ACTION [ARGS]
  rsync -a della-gpu:/scratch/gpfs/JWPILLOW/shaunak/hptp_primer/<path> <Mac path under the project's results/>
Everything else that mentions the Della host is denied before it runs. Commands that do not mention Della pass.
"""
import json
import re
import sys

ROOT = "/scratch/gpfs/JWPILLOW/shaunak/hptp_primer"
PROJECT = "/Users/shaunakbhandarkar/Downloads/hp_transfer_primer"
SAFE = r"[A-Za-z0-9_./-]+"                       # no spaces, quotes, $, ;, |, &, backticks, globs
TOUCHES_DELLA = re.compile(r"della-gpu|della[a-z0-9-]*\.princeton\.edu", re.I)
ALLOWED = [
    re.compile(r"ssh -O (check|exit) della-gpu"),
    re.compile(rf"ssh della-gpu bash {re.escape(ROOT)}/repo/slurm/della_do\.sh( {SAFE})*"),
    re.compile(rf"rsync -a della-gpu:{re.escape(ROOT)}/{SAFE} (results/|{re.escape(PROJECT)}/results/){SAFE}"),
]


def main():
    data = json.load(sys.stdin)
    cmd = (data.get("tool_input") or {}).get("command", "") or ""
    if not TOUCHES_DELLA.search(cmd):
        return 0
    c = cmd.strip()
    if any(p.fullmatch(c) for p in ALLOWED) and ".." not in c:
        return 0
    print(json.dumps({"hookSpecificOutput": {
        "hookEventName": "PreToolUse",
        "permissionDecision": "deny",
        "permissionDecisionReason": (
            "Blocked by .claude/hooks/della_guard.py: Della commands must be exactly "
            "'ssh della-gpu bash " + ROOT + "/repo/slurm/della_do.sh ACTION ...', "
            "'ssh -O check|exit della-gpu', or 'rsync -a della-gpu:" + ROOT + "/... results/...' "
            "with nothing chained. Add an action to slurm/della_do.sh (reviewed and pushed) instead."),
    }}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
