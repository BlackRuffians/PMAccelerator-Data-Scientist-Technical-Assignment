"""Coarse country name -> continent (matches common Kaggle 'country' spellings)."""

from __future__ import annotations

# One line per row: CountryName,Continent
_RAW = """
United States,North America
USA,North America
United Kingdom,Europe
UK,Europe
France,Europe
Germany,Europe
Italy,Europe
Spain,Europe
Netherlands,Europe
Belgium,Europe
Switzerland,Europe
Austria,Europe
Sweden,Europe
Norway,Europe
Finland,Europe
Denmark,Europe
Poland,Europe
Portugal,Europe
Greece,Europe
Ireland,Europe
Czech Republic,Europe
Romania,Europe
Hungary,Europe
Ukraine,Europe
Russia,Europe
Turkey,Asia
India,Asia
China,Asia
Japan,Asia
South Korea,Asia
Indonesia,Asia
Thailand,Asia
Vietnam,Asia
Philippines,Asia
Malaysia,Asia
Singapore,Asia
Pakistan,Asia
Bangladesh,Asia
Sri Lanka,Asia
Nepal,Asia
Myanmar,Asia
Afghanistan,Asia
Iran,Asia
Iraq,Asia
Israel,Asia
Saudi Arabia,Asia
United Arab Emirates,Asia
Qatar,Asia
Kuwait,Asia
Oman,Asia
Jordan,Asia
Lebanon,Asia
Syria,Asia
Yemen,Asia
Kazakhstan,Asia
Uzbekistan,Asia
Australia,Oceania
New Zealand,Oceania
Canada,North America
Mexico,North America
Guatemala,North America
Cuba,North America
Jamaica,North America
Dominican Republic,North America
Haiti,North America
Honduras,North America
Nicaragua,North America
Costa Rica,North America
Panama,North America
Brazil,South America
Argentina,South America
Chile,South America
Colombia,South America
Peru,South America
Venezuela,South America
Ecuador,South America
Bolivia,South America
Paraguay,South America
Uruguay,South America
South Africa,Africa
Egypt,Africa
Nigeria,Africa
Kenya,Africa
Ethiopia,Africa
Ghana,Africa
Morocco,Africa
Algeria,Africa
Tunisia,Africa
Tanzania,Africa
Uganda,Africa
Angola,Africa
Sudan,Africa
Mozambique,Africa
Zimbabwe,Africa
Cameroon,Africa
Ivory Coast,Africa
Senegal,Africa
Madagascar,Africa
"""


def _load_map() -> dict[str, str]:
    m: dict[str, str] = {}
    for line in _RAW.strip().splitlines():
        line = line.strip()
        if not line or "," not in line:
            continue
        country, cont = line.split(",", 1)
        m[country.strip()] = cont.strip()
    return m


COUNTRY_TO_CONTINENT: dict[str, str] = _load_map()


def continent_for_country(name: str | float | None) -> str:
    if name is None or (isinstance(name, float) and str(name) == "nan"):
        return "Other"
    key = str(name).strip()
    if not key:
        return "Other"
    return COUNTRY_TO_CONTINENT.get(key, "Other")
