"""release_notes.py META.json: a release's title (first line) and notes, from the film's facts."""
import json
import sys
from datetime import date

m = json.load(open(sys.argv[1], encoding="utf8"))
print(f"{m['title']}, from {date.fromisoformat(m['days'][0]):%A %d %B} ({m['palette']})")
print()
print(f"ECMWF IFS run {m['run']}. Colourway {m['palette']}, {m['seconds']} s, silent.")
print()
for g in m["gusts"]:
    what = "strongest forecast gust" if g["kind"] == "gust" else "strongest mean wind"
    print(f"- {date.fromisoformat(g['day']):%A}: {what} {g['mph']} mph" + (f", {g['place']}" if g["place"] else ""))
low = m.get("deepest_low")
if low:
    print(f"- Deepest low: {low['hPa']} hPa, {low['when']}")
