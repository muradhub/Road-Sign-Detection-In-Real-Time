"""Azerbaijani road-sign catalogue and the mapping from RTSD (Russian Traffic Sign Dataset) classes to it.

No public Azerbaijani detection dataset exists. Azerbaijani signs belong to the same Soviet GOST 10807-78 /
Vienna-convention family as the Russian ones (the Wikipedia article "Road signs in Azerbaijan" even illustrates most
of them with the Russian images), so RTSD's dashcam frames are re-labelled with Azerbaijani sign codes.

Every RTSD class was checked visually against the official sign images. RTSD's own codes are not always
consistent with GOST, and the mapping below corrects that:

* RTSD ``1_11`` shows a *right* curve and ``1_11_1`` a *left* curve.
* RTSD ``4_8_2`` / ``4_8_3`` show the *straight* / *right* arrows.

Signs without an Azerbaijani equivalent, and classes with too few training boxes, fall back to a group class such
as ``"3.x"`` ("Prohibitory sign (other)"): the sign is still boxed, with a generic name.
"""

from __future__ import annotations

# Sign groups: the first digit of an Azerbaijani sign code.
GROUP_NAMES: dict[str, str] = {
    "1": "Warning sign",
    "2": "Priority sign",
    "3": "Prohibitory sign",
    "4": "Mandatory sign",
    "5": "Information sign",
    "6": "Service sign",
    "7": "Additional plate",
}

# Azerbaijani sign code -> English name.
SIGN_NAMES: dict[str, str] = {
    # 1 - warning signs
    "1.1": "Level crossing with barrier",
    "1.2": "Level crossing without barrier",
    "1.5": "Tram crossing",
    "1.6.1": "Crossroads",
    "1.7": "Roundabout ahead",
    "1.8": "Traffic lights ahead",
    "1.10": "Riverbank or quayside",
    "1.11.1": "Dangerous curve to the right",
    "1.11.2": "Dangerous curve to the left",
    "1.12.1": "Double curve, first right",
    "1.12.2": "Double curve, first left",
    "1.13": "Steep descent",
    "1.14": "Steep ascent",
    "1.15": "Slippery road",
    "1.16.1": "Uneven road",
    "1.16.3": "Speed bump",
    "1.17": "Loose gravel",
    "1.18.1": "Road narrows on both sides",
    "1.18.2": "Road narrows on the right",
    "1.18.3": "Road narrows on the left",
    "1.19": "Two-way traffic",
    "1.20": "Pedestrian crossing ahead",
    "1.21": "Children",
    "1.23": "Road works",
    "1.24": "Cattle crossing",
    "1.25": "Wild animals",
    "1.28": "Low-flying aircraft",
    "1.29": "Tunnel",
    "1.30": "Other danger",
    # 2 - priority signs
    "2.1": "Priority road",
    "2.2": "End of priority road",
    "2.3.1": "Crossroads with a minor road",
    "2.3.2": "Minor road joining from the right",
    "2.3.3": "Minor road joining from the left",
    "2.4": "Give way",
    "2.5": "Stop",
    "2.6": "Give way to oncoming traffic",
    "2.7": "Priority over oncoming traffic",
    # 3 - prohibitory signs
    "3.1": "No entry",
    "3.2": "No vehicles",
    "3.4": "No trucks",
    "3.6": "No tractors",
    "3.10": "No pedestrians",
    "3.11": "Weight limit",
    "3.12": "Axle weight limit",
    "3.13": "Height limit",
    "3.14": "Width limit",
    "3.16": "Minimum distance",
    "3.18.1": "No right turn",
    "3.18.2": "No left turn",
    "3.19": "No U-turn",
    "3.20": "No overtaking",
    "3.21": "End of no-overtaking zone",
    "3.24": "Speed limit",
    "3.25": "End of speed limit",
    "3.27": "No stopping",
    "3.28": "No parking",
    "3.29": "No parking on odd days",
    "3.30": "No parking on even days",
    "3.31": "End of all restrictions",
    "3.34": "No vehicles with dangerous goods",
    "3.35": "No vehicles with explosives",
    # 4 - mandatory signs
    "4.1.1": "Go straight",
    "4.1.2": "Turn right",
    "4.1.3": "Turn left",
    "4.1.4": "Straight or right",
    "4.1.5": "Straight or left",
    "4.1.6": "Right or left",
    "4.2.1": "Keep right",
    "4.2.2": "Keep left",
    "4.2.3": "Keep right or left",
    "4.3": "Roundabout",
    "4.6": "Pedestrian path",
    "4.9.2": "Dangerous goods: go straight",
    "4.9.3": "Dangerous goods: turn right",
    # 5 - information signs
    "5.3": "Road for motor vehicles",
    "5.4": "End of road for motor vehicles",
    "5.5": "One-way road",
    "5.6": "End of one-way road",
    "5.7.1": "Exit to one-way road (arrow left)",
    "5.7.2": "Exit to one-way road (arrow right)",
    "5.8.1": "Lane directions",
    "5.8.2": "Lane direction",
    "5.8.3": "Added lane",
    "5.8.5": "End of lane",
    "5.8.7": "Lane directions (two-way road)",
    "5.9": "Bus lane",
    "5.10.1": "Road with a bus lane",
    "5.10.4": "End of road with a bus lane",
    "5.11.1": "U-turn place",
    "5.12": "Bus stop",
    "5.13": "Tram stop",
    "5.14": "Taxi stand",
    "5.15": "Parking",
    "5.16": "Pedestrian crossing",
    "5.17.2": "Underground pedestrian crossing",
    "5.17.4": "Overhead pedestrian crossing",
    "5.18": "Advisory speed",
    "5.19.1": "Dead end",
    "5.19.2": "Dead end on the right",
    "5.19.3": "Dead end on the left",
    "5.30.1": "Direction for trucks (straight)",
    "5.30.2": "Direction for trucks (right)",
    "5.30.3": "Direction for trucks (left)",
    "5.33": "Stop line",
    "5.35": "Reversible lane",
    "5.51": "Living zone",
    "5.52": "End of living zone",
    # 6 - service signs
    "6.1": "First aid",
    "6.2": "Hospital",
    "6.3": "Filling station",
    "6.4": "Car service",
    "6.5": "Car wash",
    "6.6": "Telephone",
    "6.7": "Restaurant",
    "6.11": "Rest area",
    "6.12": "Traffic police post",
    "6.15": "Toilet",
    # 7 - additional plates
    "7.1.1": "Distance to object",
    "7.1.3": "Distance to object (right)",
    "7.1.4": "Distance to object (left)",
    "7.2.1": "Zone of action",
    "7.2.2": "Zone of action (stopping/parking)",
    "7.2.3": "Zone of action (end)",
    "7.2.4": "Zone of action (you are in it)",
    "7.3.1": "Direction of action (right)",
    "7.3.2": "Direction of action (left)",
    "7.3.3": "Direction of action (both ways)",
    "7.4.1": "Vehicle type: trucks",
    "7.4.3": "Vehicle type: cars",
    "7.4.4": "Vehicle type: buses",
    "7.5.2": "Working days",
    "7.5.4": "Time of action",
    "7.6.2": "Parking method",
    "7.6.4": "Parking method",
    "7.8": "Paid services",
    "7.13": "Direction of the main road",
    "7.14": "Traffic lane",
    "7.15": "Blind pedestrians",
    "7.16": "Wet road surface",
    "7.17": "Disabled persons",
    "7.18": "Except disabled persons",
}
# One "other" fallback class per group, e.g. "3.x" = "Prohibitory sign (other)".
SIGN_NAMES.update({f"{group}.x": f"{name} (other)" for group, name in GROUP_NAMES.items()})

# RTSD class (GOST R 52290-2004 code as written in RTSD) -> Azerbaijani sign code.
RTSD_TO_AZ: dict[str, str] = {
    # warning
    "1_1": "1.1", "1_2": "1.2", "1_5": "1.5", "1_6": "1.6.1", "1_7": "1.7", "1_8": "1.8", "1_10": "1.10",
    "1_11": "1.11.1", "1_11_1": "1.11.2", "1_12": "1.12.1", "1_12_2": "1.12.2", "1_13": "1.13", "1_14": "1.14",
    "1_15": "1.15", "1_16": "1.16.1", "1_17": "1.16.3", "1_18": "1.17", "1_20": "1.18.1", "1_20_2": "1.18.2",
    "1_20_3": "1.18.3", "1_21": "1.19", "1_22": "1.20", "1_23": "1.21", "1_25": "1.23", "1_26": "1.24",
    "1_27": "1.25", "1_30": "1.28", "1_31": "1.29", "1_33": "1.30",
    # priority
    "2_1": "2.1", "2_2": "2.2", "2_3": "2.3.1", "2_3_2": "2.3.2", "2_3_3": "2.3.3", "2_3_4": "2.3.2",
    "2_3_5": "2.3.3", "2_3_6": "2.3.2", "2_4": "2.4", "2_5": "2.5", "2_6": "2.6", "2_7": "2.7",
    # prohibitory
    "3_1": "3.1", "3_2": "3.2", "3_4": "3.4", "3_4_1": "3.4", "3_6": "3.6", "3_10": "3.10", "3_11": "3.11",
    "3_12": "3.12", "3_13": "3.13", "3_14": "3.14", "3_16": "3.16", "3_18": "3.18.1", "3_18_2": "3.18.2",
    "3_19": "3.19", "3_20": "3.20", "3_21": "3.21", "3_24": "3.24", "3_25": "3.25", "3_27": "3.27",
    "3_28": "3.28", "3_29": "3.29", "3_30": "3.30", "3_31": "3.31", "3_32": "3.34", "3_33": "3.35",
    # mandatory
    "4_1_1": "4.1.1", "4_1_2": "4.1.2", "4_1_2_1": "4.1.2", "4_1_2_2": "4.1.3", "4_1_3": "4.1.3",
    "4_1_4": "4.1.4", "4_1_5": "4.1.5", "4_1_6": "4.1.6", "4_2_1": "4.2.1", "4_2_2": "4.2.2", "4_2_3": "4.2.3",
    "4_3": "4.3", "4_5": "4.6", "4_8_2": "4.9.2", "4_8_3": "4.9.3",
    # information (RTSD groups 5 and 6 both map to Azerbaijani group 5)
    "5_3": "5.3", "5_4": "5.4", "5_5": "5.5", "5_6": "5.6", "5_7_1": "5.7.2", "5_7_2": "5.7.1", "5_8": "5.35",
    "5_11": "5.10.1", "5_12": "5.10.4", "5_14": "5.9", "5_15_1": "5.8.1", "5_15_2": "5.8.2", "5_15_2_2": "5.8.1",
    "5_15_3": "5.8.3", "5_15_5": "5.8.5", "5_15_7": "5.8.7", "5_16": "5.12", "5_17": "5.13", "5_18": "5.14",
    "5_19_1": "5.16", "5_21": "5.51", "5_22": "5.52",
    "6_2": "5.18", "6_3_1": "5.11.1", "6_4": "5.15", "6_6": "5.17.2", "6_7": "5.17.4", "6_8_1": "5.19.1",
    "6_8_2": "5.19.2", "6_8_3": "5.19.3", "6_15_1": "5.30.1", "6_15_2": "5.30.2", "6_15_3": "5.30.3",
    "6_16": "5.33",
    # service
    "7_1": "6.1", "7_2": "6.2", "7_3": "6.3", "7_4": "6.4", "7_5": "6.5", "7_6": "6.6", "7_7": "6.7",
    "7_11": "6.11", "7_12": "6.12", "7_18": "6.15",
    # additional plates
    "8_1_1": "7.1.1", "8_1_3": "7.1.3", "8_1_4": "7.1.4", "8_2_1": "7.2.1", "8_2_2": "7.2.2", "8_2_3": "7.2.3",
    "8_2_4": "7.2.4", "8_3_1": "7.3.1", "8_3_2": "7.3.2", "8_3_3": "7.3.3", "8_4_1": "7.4.1", "8_4_3": "7.4.3",
    "8_4_4": "7.4.4", "8_5_2": "7.5.2", "8_5_4": "7.5.4", "8_6_2": "7.6.2", "8_6_4": "7.6.4", "8_8": "7.8",
    "8_13": "7.13", "8_13_1": "7.13", "8_14": "7.14", "8_15": "7.15", "8_16": "7.16", "8_17": "7.17",
    "8_18": "7.18",
}

# RTSD classes with no Azerbaijani counterpart -> Azerbaijani group whose "other" class they join.
UNMAPPED_RTSD_TO_GROUP: dict[str, str] = {
    "1_19": "1",  # dangerous roadside (exists in Azerbaijan only as additional plate 7.12)
    "5_20": "5",  # artificial hump, blue information sign
    "7_14": "6",  # international transport control point
    "7_15": "6",  # traffic-information radio frequency
    "8_23": "7",  # photo/video enforcement plate
}

# RTSD top-level group -> Azerbaijani group, used for RTSD classes not listed above.
RTSD_GROUP_TO_AZ: dict[str, str] = {"1": "1", "2": "2", "3": "3", "4": "4", "5": "5", "6": "5", "7": "6", "8": "7"}

# Documentation for non-obvious mappings; copied into classes.json.
MAPPING_NOTES: dict[str, str] = {
    "1_11": "RTSD '1_11' shows a RIGHT curve (GOST 1.11.1), verified visually",
    "1_11_1": "shows a LEFT curve (GOST 1.11.2), verified visually",
    "4_8_2": "shows the 'straight' arrow (GOST 4.8.1), verified visually",
    "4_8_3": "shows the 'right' arrow (GOST 4.8.2), verified visually",
    "4_1_2_1": "horizontal-arrow variant of 'turn right'",
    "4_1_2_2": "horizontal-arrow variant of 'turn left'",
    "2_3_4": "junction-geometry variant (minor road from the right)",
    "2_3_5": "variant (minor road from the left)",
    "2_3_6": "variant (minor road from the right)",
    "3_4": "variant with mass limit, e.g. '8t'",
    "5_15_2_2": "multi-lane variant, same meaning as 5.8.1",
    "5_19_1": "both mirror versions (AZ 5.16.1 / 5.16.2) merged",
    "5_16": "approximate: the Azerbaijani bus-stop sign also carries the word 'AVTOBUS'",
    "5_17": "approximate: the Azerbaijani sign carries the word 'TRAMVAY'",
    "5_18": "approximate: the Azerbaijani sign carries the word 'TAKSI'",
    "7_12": "approximate: Russian 'DPS' text (Cyrillic) vs Azerbaijani 'DYP' (road police)",
    "6_16": "approximate: 'STOP' written in Cyrillic vs Latin script",
    "5_7_1": "arrow direction -> Azerbaijani code taken from Wikipedia's image assignment, verify",
    "5_7_2": "see 5_7_1",
    "8_1_1": "distance written with Cyrillic 'm' vs Latin 'm'",
}


def code_sort_key(code: str) -> list[int]:
    """Natural sort key for sign codes: ``1.2 < 1.10 < 1.x``."""
    return [int(part) if part.isdigit() else 999 for part in code.split(".")]


def group_fallback(code: str) -> str:
    """The group "other" class of a code, e.g. ``"3.24" -> "3.x"``."""
    return code.split(".")[0] + ".x"


def map_rtsd_class(rtsd_class: str) -> str:
    """Azerbaijani sign code for an RTSD class name (e.g. ``"5_19_1" -> "5.16"``), falling back to a group class."""
    if rtsd_class in RTSD_TO_AZ:
        return RTSD_TO_AZ[rtsd_class]
    group = UNMAPPED_RTSD_TO_GROUP.get(rtsd_class, RTSD_GROUP_TO_AZ.get(rtsd_class.split("_")[0], "1"))
    return f"{group}.x"


def all_rtsd_classes() -> list[str]:
    """Every RTSD class the catalogue knows about, in natural order."""
    return sorted(set(RTSD_TO_AZ) | set(UNMAPPED_RTSD_TO_GROUP), key=lambda r: code_sort_key(r.replace("_", ".")))
