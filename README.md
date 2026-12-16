# Warm Sector forecast film

A pastel film of the next three days' weather over the UK for [Warm Sector](https://warmsector.com): the wind as
drifting particles coloured by force, rain as a soft wash, isobars and lows, and each day's strongest forecast gust.
It renders on GitHub Actions every other day, in a different colourway each time, and is published as a release.

    pip install -r requirements.txt
    python make_film.py out                  # film.mp4, cover.jpg, meta.json
    python make_film.py out --sheet          # one still per colourway, side by side
    python make_film.py out --palette sea-glass --stills 2,7,12

Every colour and number is a model value from ECMWF's IFS forecast, nothing estimated. The data is read from the
public files Flood Forecast publishes (`https://radarvps.floodforecast.co.uk`).

## Credits

- Forecast: ECMWF IFS open data, CC BY 4.0.
- Coastlines and countries: Natural Earth (public domain).
- UK county boundaries: Office for National Statistics, Open Government Licence v3.0. Contains OS data © Crown
  copyright and database right.
- Fonts: Gloock and Inter, SIL Open Font License 1.1 (see `fonts/`).
