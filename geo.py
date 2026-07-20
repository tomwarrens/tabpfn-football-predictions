"""Geographic facts for travel/climate features: each national team's home point (capital city)
and each tournament venue city, as (lat, lon, elevation_m). Coordinates are public facts (not
copyrightable), entered to ~0.1 deg (~11 km) which is ample for great-circle distance, a
longitude-based jet-lag proxy, and a coarse altitude term. Keep this in the repo so predictions
reproduce with no external fetch.

    from geo import TEAM, VENUE, haversine_km
"""
from math import asin, cos, radians, sin, sqrt

# team -> (lat, lon, capital_elevation_m). Home point = capital (football association seat).
TEAM = {
    "Algeria": (36.8, 3.1, 0), "Argentina": (-34.6, -58.4, 25), "Australia": (-35.3, 149.1, 580),
    "Austria": (48.2, 16.4, 190), "Belgium": (50.8, 4.4, 60), "Bolivia": (-16.5, -68.1, 3640),
    "Bosnia and Herzegovina": (43.9, 18.4, 500), "Brazil": (-15.8, -47.9, 1170),
    "Canada": (45.4, -75.7, 70), "Cape Verde": (14.9, -23.5, 0), "Chile": (-33.4, -70.6, 520),
    "Colombia": (4.7, -74.1, 2640), "Costa Rica": (9.9, -84.1, 1170), "Croatia": (45.8, 16.0, 120),
    "Czech Republic": (50.1, 14.4, 200), "DR Congo": (-4.3, 15.3, 280), "Denmark": (55.7, 12.6, 10),
    "Ecuador": (-0.2, -78.5, 2850), "Egypt": (30.0, 31.2, 75), "England": (51.5, -0.1, 15),
    "France": (48.9, 2.3, 35), "Georgia": (41.7, 44.8, 450), "Germany": (52.5, 13.4, 35),
    "Ghana": (5.6, -0.2, 60), "Greece": (38.0, 23.7, 80), "Hungary": (47.5, 19.0, 100),
    "Iceland": (64.1, -21.9, 30), "Italy": (41.9, 12.5, 20), "Ivory Coast": (5.3, -4.0, 20),
    "Japan": (35.7, 139.7, 40), "Mexico": (19.4, -99.1, 2240), "Morocco": (34.0, -6.8, 50),
    "Netherlands": (52.4, 4.9, 0), "Nigeria": (9.1, 7.4, 480), "Northern Ireland": (54.6, -5.9, 15),
    "Norway": (59.9, 10.8, 25), "Panama": (9.0, -79.5, 10), "Paraguay": (-25.3, -57.6, 80),
    "Peru": (-12.0, -77.0, 150), "Poland": (52.2, 21.0, 110), "Portugal": (38.7, -9.1, 10),
    "Republic of Ireland": (53.3, -6.3, 20), "Romania": (44.4, 26.1, 80), "Russia": (55.8, 37.6, 150),
    "Senegal": (14.7, -17.5, 20), "Slovakia": (48.1, 17.1, 130), "Slovenia": (46.1, 14.5, 295),
    "South Africa": (-26.2, 28.0, 1700), "South Korea": (37.6, 127.0, 40), "Spain": (40.4, -3.7, 660),
    "Sweden": (59.3, 18.1, 30), "Switzerland": (46.9, 7.4, 540), "Turkey": (39.9, 32.9, 940),
    "Ukraine": (50.5, 30.5, 180), "United States": (38.9, -77.0, 30), "Uruguay": (-34.9, -56.2, 40),
    "Venezuela": (10.5, -66.9, 900), "Wales": (51.5, -3.2, 10),
}

# venue city -> (lat, lon, elevation_m). Keyed by the city string in results.csv.
VENUE = {
    "Baku": (40.4, 49.9, 0),
    # Brazil 2014 WC / Copa 2019, 2021
    "Belo Horizonte": (-19.9, -43.9, 850), "Brasília": (-15.8, -47.9, 1170),
    "Fortaleza": (-3.7, -38.5, 20), "Goiânia": (-16.7, -49.3, 750), "Porto Alegre": (-30.0, -51.2, 10),
    "Recife": (-8.0, -34.9, 10), "Rio de Janeiro": (-22.9, -43.2, 5), "Salvador": (-13.0, -38.5, 8),
    "São Paulo": (-23.5, -46.6, 760),
    # Canada 2026
    "Toronto": (43.7, -79.4, 80), "Vancouver": (49.3, -123.1, 5),
    # Chile Copa 2015
    "Concepción": (-36.8, -73.0, 10), "Santiago": (-33.4, -70.6, 520),
    "Temuco": (-38.7, -72.6, 110), "Viña del Mar": (-33.0, -71.6, 5),
    # Euro 2020/21 host cities
    "Copenhagen": (55.7, 12.6, 10), "London": (51.6, -0.3, 15), "Budapest": (47.5, 19.0, 100),
    "Rome": (41.9, 12.5, 20), "Amsterdam": (52.4, 4.9, 0), "Bucharest": (44.4, 26.1, 80),
    "Glasgow": (55.9, -4.3, 40), "Seville": (37.4, -6.0, 10),
    # France Euro 2016
    "Bordeaux": (44.8, -0.6, 20), "Lens": (50.4, 2.8, 40), "Lyon": (45.8, 4.8, 170),
    "Marseille": (43.3, 5.4, 10), "Nice": (43.7, 7.3, 10), "Paris": (48.9, 2.3, 35),
    "Saint-Denis": (48.9, 2.4, 35), "Saint-Étienne": (45.4, 4.4, 520), "Toulouse": (43.6, 1.4, 150),
    "Villeneuve-d'Ascq": (50.6, 3.1, 30),
    # Germany 2006 WC / Euro 2024
    "Berlin": (52.5, 13.4, 35), "Cologne": (50.9, 7.0, 50), "Dortmund": (51.5, 7.5, 90),
    "Düsseldorf": (51.2, 6.8, 40), "Frankfurt": (50.1, 8.7, 110), "Gelsenkirchen": (51.5, 7.1, 50),
    "Hamburg": (53.6, 10.0, 10), "Hanover": (52.4, 9.7, 55), "Kaiserslautern": (49.4, 7.8, 250),
    "Leipzig": (51.3, 12.4, 110), "Munich": (48.1, 11.6, 520), "Nuremberg": (49.5, 11.1, 310),
    "Stuttgart": (48.8, 9.2, 250),
    # Japan / South Korea 2002 WC
    "Fukuroi": (34.8, 137.9, 60), "Kobe": (34.7, 135.2, 10), "Niigata": (37.9, 139.0, 5),
    "Osaka": (34.7, 135.5, 10), "Rifu": (38.3, 140.9, 30), "Saitama": (35.9, 139.6, 10),
    "Yokohama": (35.4, 139.6, 10), "Ōita": (33.2, 131.6, 30),
    "Daegu": (35.9, 128.6, 50), "Daejeon": (36.4, 127.4, 60), "Gwangju": (35.2, 126.9, 30),
    "Jeonju": (35.8, 127.1, 50), "Seogwipo": (33.3, 126.6, 50), "Seoul": (37.6, 127.0, 40),
    "Suwon": (37.3, 127.0, 40), "Ulsan": (35.5, 129.3, 15),
    # Mexico 2026
    "Guadalupe": (25.7, -100.2, 500), "Mexico City": (19.4, -99.1, 2240), "Zapopan": (20.7, -103.4, 1560),
    # Qatar 2022 WC
    "Al Khor": (25.7, 51.5, 10), "Al Rayyan": (25.3, 51.4, 15), "Al Wakrah": (25.2, 51.6, 5),
    "Doha": (25.3, 51.5, 10), "Lusail": (25.4, 51.5, 10),
    # Russia 2018 WC
    "Kazan": (55.8, 49.1, 60), "Moscow": (55.8, 37.6, 150), "Nizhny Novgorod": (56.3, 44.0, 70),
    "Rostov-on-Don": (47.2, 39.7, 50), "Saint Petersburg": (59.9, 30.3, 10), "Samara": (53.2, 50.2, 100),
    "Sochi": (43.6, 39.7, 30),
    # South Africa 2010 WC
    "Bloemfontein": (-29.1, 26.2, 1395), "Cape Town": (-33.9, 18.4, 25), "Durban": (-29.9, 31.0, 10),
    "Johannesburg": (-26.2, 28.0, 1750), "Port Elizabeth": (-34.0, 25.6, 60), "Pretoria": (-25.7, 28.2, 1340),
    "Rustenburg": (-25.7, 27.2, 1500),
    # United States 2026 / Copa 2016, 2024
    "Arlington": (32.7, -97.1, 180), "Atlanta": (33.7, -84.4, 320), "Charlotte": (35.2, -80.8, 230),
    "Chicago": (41.9, -87.6, 180), "East Rutherford": (40.8, -74.1, 5), "Foxborough": (42.1, -71.3, 90),
    "Glendale": (33.5, -112.2, 340), "Houston": (29.7, -95.4, 15), "Inglewood": (34.0, -118.3, 30),
    "Kansas City": (39.1, -94.6, 270), "Las Vegas": (36.2, -115.2, 620), "Miami Gardens": (26.0, -80.2, 5),
    "Philadelphia": (39.9, -75.2, 15), "Santa Clara": (37.4, -122.0, 10), "Seattle": (47.6, -122.3, 50),
}


def haversine_km(lat1, lon1, lat2, lon2):
    """Great-circle distance in km between two (lat, lon) points in degrees."""
    lat1, lon1, lat2, lon2 = map(radians, (lat1, lon1, lat2, lon2))
    dlat, dlon = lat2 - lat1, lon2 - lon1
    h = sin(dlat / 2) ** 2 + cos(lat1) * cos(lat2) * sin(dlon / 2) ** 2
    return 2 * 6371.0 * asin(sqrt(h))
