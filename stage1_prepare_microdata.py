#!/usr/bin/env python3
"""
Stage 1: Microdata Ingestion, Weighting & ICATUS Harmonization Pipeline

Datasets:
  1. India Time Use Survey (TUS) 2024 (MoSPI / NSSO, Catalog DDI-IND-NSO-TUS-2024-24)
     - Supports both official CSV exports (tus106HH.csv, tus106PER.csv) and fixed-width
       text files driven by Data_Layout_TUS_2024.xlsx:
         * TUS106HH.TXT  (132 bytes + newline, 37 fields)
         * TUS106PER.TXT (104 bytes + newline, 41 fields)
     - Verified weighting (README_TUS_2024.docx, Section B "Note for users"):
       * MULT (10 bytes) stores the stratum x substratum multiplier with two implied
         decimal places. For estimates based on all sub-rounds pooled together:
           Final Weight = MLT / 100   (i.e. MULT / 100.0, with NO NSC divisor).
     - Verified Major_Activity_Flag (Instructions_TUS_2024.pdf, Vol. I, Ch. 3):
       * Section 3.6.14 (p. C-24), Section 3.6.21 (p. C-29), Section 3.6.22(8) (p. C-33),
         and FAQ 21 (p. C-38): Block 6 Column 9 codes "1" = major activity, "2" = minor.
       * (Note: CODEs for Blocks of Sch 10.6.xlsx omits Block 6 Col 09; verified from
         Instructions_TUS_2024.pdf instead.)
  2. American Time Use Survey (ATUS) 2024 (U.S. Bureau of Labor Statistics)
     - atusresp_2024.dat, atuscps_2024.dat, atussum_2024.dat

Produces harmonized person-level datasets containing:
  - X: Explicit sociodemographic & household attribute vector
  - Y_alloc: 9-division ICATUS 2016 daily time allocation (minutes, sums to 1440)
  - Y_seq: 48 half-hour time-slot dominant activity codes (04:00 to 04:00, values 1..9)
  - w_raw: Raw survey sampling weight (default: MULT / 100.0 per README_TUS_2024.docx)
  - w_norm: Normalized probability weight (sums to 1.0)

NOTE: Do not run or report empirical results until all required inputs (including ATUS
2024 microdata and the 58-attribute taxonomy/feasibility rule files) are ready.
"""

import argparse
import json
import math
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

# ==============================================================================
# 1. OFFICIAL INDIA TUS 2024 FIXED-WIDTH LAYOUTS & CSV COLUMN ALIASES
#    Fixed-width tuple format: (field_name, start_byte_1idx, end_byte_1idx, dtype)
#    Grounded in Data_Layout_TUS_2024.xlsx and tus106HH.csv / tus106PER.csv headers
# ==============================================================================
FixedField = Tuple[str, int, int, str]

TUS106HH_RECORD_BYTES = 132
TUS106HH_LAYOUT: List[FixedField] = [
    ("Schedule_ID", 1, 3, "str"),                      # "TUS" Generated
    ("FSU_Serial_No", 4, 8, "str"),                    # Block 1, Item 1
    ("Schedule", 9, 11, "str"),                        # "106" Generated
    ("Survey_Year", 12, 15, "str"),                    # "2024" Generated
    ("Sector", 16, 16, "str"),                         # Rural / Urban
    ("NSS_Region", 17, 19, "str"),                     # First 2 digits = State Code
    ("District", 20, 21, "str"),
    ("Stratum", 22, 24, "str"),
    ("Sub_Stratum", 25, 27, "str"),
    ("Sub_Round", 28, 28, "str"),
    ("FOD_Sub_Region", 29, 32, "str"),
    ("Sample_HH_No", 33, 34, "str"),                   # Block 1, Item 6
    ("Informant_Sl_No", 35, 37, "str"),                # CSV alias: Informant_SlNo
    ("Response_Code", 38, 38, "str"),                  # Block 1, Item 8
    ("Survey_Code", 39, 39, "str"),                    # Block 1, Item 9
    ("Reason_Substitution", 40, 40, "str"),            # CSV alias: Reason_for_Substitution
    ("HH_Size", 41, 43, "int"),                        # CSV alias: Household_Size
    ("Religion", 44, 44, "str"),                       # Block 4, Item 2
    ("Social_Group", 45, 45, "str"),                   # Block 4, Item 3
    ("Land_Possessed_Code", 46, 47, "str"),            # CSV alias: Land_Possessed
    ("UCE_Purchase_A", 48, 57, "float"),               # CSV alias: Exp_Purchase_A
    ("UCE_Home_Grown_B", 58, 67, "float"),             # CSV alias: Exp_Imputed_B
    ("UCE_Kind_C", 68, 77, "float"),                   # CSV alias: Exp_Imputed_C
    ("UCE_Clothing_365d_D", 78, 87, "float"),          # CSV alias: Exp_Clothing_D
    ("UCE_Durable_365d_E", 88, 97, "float"),           # CSV alias: Exp_Durables_E
    ("UMCE", 98, 107, "float"),                        # CSV alias: Monthly_Exp_E_Total
    ("Primary_Cooking_Energy", 108, 109, "str"),       # CSV alias: Energy_Cooking
    ("Primary_Lighting_Energy", 110, 110, "str"),      # CSV alias: Energy_Lighting
    ("Washing_Clothes_Type", 111, 111, "str"),         # CSV alias: Clothes_Washing_Type
    ("Sweeping_Floor_Type", 112, 112, "str"),          # CSV alias: Floor_Sweeping_Type
    ("Dwelling_Unit", 113, 113, "str"),                # Block 4, Item 15
    ("Dwelling_Structure_Type", 114, 114, "str"),      # CSV alias: Structure_Type
    ("Member_Needs_Special_Care", 115, 115, "str"),    # CSV alias: Special_Care_Member
    ("Caregiver_Available", 116, 116, "str"),          # CSV alias: Care_Giver_Available
    ("Time_To_Canvass_Min", 117, 119, "int"),          # CSV alias: Time_to_Canvass
    ("NSC", 120, 122, "float"),
    ("MULT", 123, 132, "float"),
]

TUS106PER_RECORD_BYTES = 104
TUS106PER_LAYOUT: List[FixedField] = [
    ("Schedule_ID", 1, 3, "str"),                      # "TUS" Generated
    ("FSU_Serial_No", 4, 8, "str"),                    # Block 1, Item 1
    ("Schedule", 9, 11, "str"),                        # "106" Generated
    ("Survey_Year", 12, 15, "str"),                    # "2024" Generated
    ("Sector", 16, 16, "str"),
    ("NSS_Region", 17, 19, "str"),
    ("District", 20, 21, "str"),
    ("Stratum", 22, 24, "str"),
    ("Sub_Stratum", 25, 27, "str"),
    ("Sub_Round", 28, 28, "str"),
    ("FOD_Sub_Region", 29, 32, "str"),
    ("Sample_HH_No", 33, 34, "str"),                   # Block 1, Item 4
    ("Person_Serial_No", 35, 37, "str"),               # Block 3, Col 1
    ("Relation_to_Head", 38, 38, "str"),               # Block 3, Col 3
    ("Gender", 39, 39, "str"),                         # Block 3, Col 4
    ("Age", 40, 42, "int"),                            # Block 3, Col 5
    ("Marital_Status", 43, 43, "str"),                 # Block 3, Col 6
    ("Highest_Education", 44, 45, "str"),              # Block 3, Col 7
    ("Principal_Activity_Status", 46, 47, "str"),      # Block 3, Col 8
    ("NIC_2008_2Digit", 48, 49, "str"),                # CSV alias: NIC_Industry_Code
    ("B5_Member_Serial_No", 50, 52, "str"),            # CSV alias: Member_Serial_No
    ("B5_Age", 53, 55, "int"),                         # CSV alias: Member_Age
    ("B5_Informant_Serial_No", 56, 58, "str"),         # CSV alias: Informant_Serial_No
    ("B5_Informant_Gender", 59, 59, "str"),            # CSV alias: Informant_Gender
    ("Day_of_Week", 60, 60, "str"),                    # Block 5, Item 5
    ("Type_of_Day", 61, 61, "str"),                    # Block 5, Item 6
    ("B5_Response_Code", 62, 62, "str"),               # CSV alias: Response_Code
    ("B6_Member_Serial_No", 63, 65, "str"),            # CSV alias: Activity_Member_Serial_No
    ("B6_Age", 66, 68, "int"),                         # CSV alias: Activity_Member_Age
    ("Activity_Serial_No", 69, 71, "str"),             # Block 6, Col 3
    ("Time_From", 72, 76, "str"),                      # Block 6, Col 4 (HH:MM)
    ("Time_To", 77, 81, "str"),                        # Block 6, Col 5 (HH:MM)
    ("Multiple_Activity_Flag", 82, 82, "str"),         # Block 6, Col 6
    ("Simultaneous_Activity_Flag", 83, 83, "str"),     # Block 6, Col 7
    ("Major_Activity_Flag", 84, 84, "str"),            # Block 6, Col 9
    ("Activity_Code_3Digit", 85, 87, "str"),           # Block 6, Col 10
    ("Activity_Location", 88, 88, "str"),              # Block 6, Col 11
    ("Unpaid_Paid_Status", 89, 90, "str"),             # Block 6, Col 12
    ("Enterprise_Type", 91, 91, "str"),                # Block 6, Col 13
    ("NSC", 92, 94, "float"),
    ("MULT", 95, 104, "float"),
]

# Explicit header aliases mapping canonical TXT layout names <-> actual tus106HH.csv / tus106PER.csv headers
INDIA_HH_COL_ALIASES: Dict[str, List[str]] = {
    "FSU_Serial_No": ["FSU_Serial_No", "FSU"],
    "Sample_HH_No": ["Sample_HH_No", "HH_No", "Sample_Household_No"],
    "Sector": ["Sector"],
    "NSS_Region": ["NSS_Region", "NSS-Region"],
    "District": ["District"],
    "HH_Size": ["Household_Size", "HH_Size"],
    "Religion": ["Religion"],
    "Social_Group": ["Social_Group"],
    "Land_Possessed_Code": ["Land_Possessed", "Land_Possessed_Code"],
    "UMCE": ["Monthly_Exp_E_Total", "UMCE"],
    "Primary_Cooking_Energy": ["Energy_Cooking", "Primary_Cooking_Energy", "Cooking_Energy"],
    "Primary_Lighting_Energy": ["Energy_Lighting", "Primary_Lighting_Energy"],
    "Washing_Clothes_Type": ["Clothes_Washing_Type", "Washing_Clothes_Type"],
    "Sweeping_Floor_Type": ["Floor_Sweeping_Type", "Sweeping_Floor_Type"],
    "Dwelling_Unit": ["Dwelling_Unit"],
    "Dwelling_Structure_Type": ["Structure_Type", "Dwelling_Structure_Type"],
    "Member_Needs_Special_Care": ["Special_Care_Member", "Member_Needs_Special_Care"],
    "Caregiver_Available": ["Care_Giver_Available", "Caregiver_Available"],
}

INDIA_PER_COL_ALIASES: Dict[str, List[str]] = {
    "FSU_Serial_No": ["FSU_Serial_No", "FSU"],
    "Sample_HH_No": ["Sample_HH_No", "HH_No", "Sample_Household_No"],
    "Person_Serial_No": [
        "Person_Serial_No",
        "Activity_Member_Serial_No",
        "Member_Serial_No",
        "Person_Srl_No",
        "Pers_Srl_No",
    ],
    "Activity_Member_Serial_No": ["Activity_Member_Serial_No", "B6_Member_Serial_No"],
    "Relation_to_Head": ["Relation_to_Head"],
    "Gender": ["Gender", "Sex"],
    "Age": ["Age", "Member_Age", "Activity_Member_Age"],
    "Marital_Status": ["Marital_Status"],
    "Highest_Education": ["Highest_Education", "General_Education", "Education"],
    "Principal_Activity_Status": [
        "Principal_Activity_Status",
        "Usual_Principal_Activity",
        "Employment_Status",
    ],
    "NIC_2008_2Digit": ["NIC_Industry_Code", "NIC_2008_2Digit"],
    "Day_of_Week": ["Day_of_Week", "Diary_Day"],
    "Type_of_Day": ["Type_of_Day"],
    "Time_From": ["Time_From", "From_Time"],
    "Time_To": ["Time_To", "To_Time"],
    "Major_Activity_Flag": ["Major_Activity_Flag", "Is_Major_Activity"],
    "Activity_Code_3Digit": ["Activity_Code_3Digit", "Activity_Code"],
    "NSC": ["NSC"],
    "MULT": ["MULT", "Multiplier", "Weight"],
}

# Official State codes from Sheet "State code" in Data_Layout_TUS_2024.xlsx
INDIA_TUS_STATE_CODES: Dict[str, str] = {
    "01": "Jammu & Kashmir",
    "02": "Himachal Pradesh",
    "03": "Punjab",
    "04": "Chandigarh",
    "05": "Uttarakhand",
    "06": "Haryana",
    "07": "Delhi",
    "08": "Rajasthan",
    "09": "Uttar Pradesh",
    "10": "Bihar",
    "11": "Sikkim",
    "12": "Arunachal Pradesh",
    "13": "Nagaland",
    "14": "Manipur",
    "15": "Mizoram",
    "16": "Tripura",
    "17": "Meghalaya",
    "18": "Assam",
    "19": "West Bengal",
    "20": "Jharkhand",
    "21": "Odisha",
    "22": "Chhattisgarh",
    "23": "Madhya Pradesh",
    "24": "Gujarat",
    "25": "D & N. Haveli & Daman & Diu",
    "27": "Maharashtra",
    "28": "Andhra Pradesh",
    "29": "Karnataka",
    "30": "Goa",
    "31": "Lakshadweep",
    "32": "Kerala",
    "33": "Tamilnadu",
    "34": "Puduchery",
    "35": "Andaman & N. Island",
    "36": "Telangana",
    "37": "Ladakh",
}


# ==============================================================================
# 2. VERIFIED VALUE CODEBOOKS & POOLED WEIGHT SCALING
#    Sources:
#      - CODEs for Blocks of Sch 10.6.xlsx (Blocks 1, 3, 4, 5, 6)
#      - Instructions_TUS_2024.pdf (Vol. I, Ch. 3, esp. Sec. 3.6.14 for Col 9)
#      - README_TUS_2024.docx (Sec. B: pooled sub-rounds weight = MLT / 100)
# ==============================================================================
INDIA_TUS_VALUE_MAPPINGS: Dict[str, Optional[Dict[str, str]]] = {
    # Note: Sector is not listed in CODEs for Blocks of Sch 10.6.xlsx; keep raw code
    "Sector": None,
    "Relation_to_Head": {
        "1": "self",
        "2": "spouse of head",
        "3": "married child",
        "4": "spouse of married child",
        "5": "unmarried child",
        "6": "grandchild",
        "7": "father/mother/father-in-law/mother-in-law",
        "8": "brother/sister/in-law/other relatives",
        "9": "servants/employees/other non-relatives",
    },
    "Gender": {"1": "male", "2": "female", "3": "transgender"},
    "Marital_Status": {
        "1": "never married",
        "2": "currently married",
        "3": "widowed",
        "4": "divorced/separated",
    },
    "Highest_Education": {
        "01": "not literate",
        "02": "literate: below primary",
        "03": "literate: primary",
        "04": "literate: upper primary/middle",
        "05": "literate: secondary",
        "06": "literate: higher secondary",
        "07": "diploma/certificate (up to secondary)",
        "08": "diploma/certificate (higher secondary)",
        "10": "diploma/certificate (graduation & above)",
        "11": "graduate",
        "12": "post graduate and above",
    },
    "Principal_Activity_Status": {
        "11": "self-employed: own account worker",
        "12": "self-employed: employer",
        "21": "unpaid family worker (helper)",
        "31": "regular salaried/wage employee",
        "41": "casual wage labour: public works",
        "51": "casual wage labour: other",
        "81": "unemployed (seeking/available)",
        "91": "attended educational institution",
        "92": "attended domestic duties only",
        "93": "domestic duties + free collection/tailoring/weaving",
        "94": "rentiers/pensioners/remittance recipients",
        "95": "not able to work due to disability",
        "97": "others",
    },
    "Religion": {
        "1": "Hinduism",
        "2": "Islam",
        "3": "Christianity",
        "4": "Sikhism",
        "5": "Jainism",
        "6": "Buddhism",
        "7": "Zoroastrianism",
        "9": "others",
    },
    "Social_Group": {
        "1": "scheduled tribe",
        "2": "scheduled caste",
        "3": "other backward class",
        "9": "others",
    },
    "Land_Possessed": {
        "01": "<0.01 acre",
        "02": "0.01-0.05 acre",
        "03": "0.05-0.5 acre",
        "04": "0.5-1.0 acre",
        "05": "1.0-2.5 acre",
        "06": "2.5-5.0 acre",
        "07": "5.0-7.5 acre",
        "08": "7.5-10.0 acre",
        "10": "10.0-15.0 acre",
        "11": "15.0-20.0 acre",
        "12": ">=20 acre",
        "99": "no land possessed",  # Instructions_TUS_2024.pdf Sec 3.4.4 / FAQ 2
    },
    "Energy_Cooking": {
        "01": "firewood and chips",
        "02": "LPG",
        "03": "other natural gas",
        "04": "dung cake",
        "05": "kerosene",
        "06": "coke or coal",
        "07": "gobar gas",
        "08": "other biogas",
        "10": "charcoal",
        "11": "electricity (incl. solar/wind)",
        "12": "no cooking arrangement",
        "19": "others",
    },
    "Energy_Lighting": {
        "1": "electricity (incl. solar/wind)",
        "2": "kerosene",
        "3": "other oil",
        "4": "gas",
        "5": "candle",
        "6": "no lighting arrangement",
        "9": "others",
    },
    "Clothes_Washing_Type": {
        "1": "mechanical by household members",
        "2": "manual by household members",
        "3": "by outsourcing",
    },
    "Floor_Sweeping_Type": {
        "1": "mechanical by household members",
        "2": "manual by household members",
        "3": "by outsourcing",
    },
    "Dwelling_Unit": {
        "1": "owned",
        "2": "hired",
        "3": "no dwelling unit",
        "9": "others",
    },
    "Structure_Type": {"1": "kutcha", "2": "semi-pucca", "3": "pucca"},
    "Special_Care_Member": {"1": "yes", "2": "no"},
    "Care_Giver_Available": {"1": "yes", "2": "no"},
    "Day_of_Week": {
        "1": "Monday",
        "2": "Tuesday",
        "3": "Wednesday",
        "4": "Thursday",
        "5": "Friday",
        "6": "Saturday",
        "7": "Sunday",
    },
    "Type_of_Day": {"1": "normal day", "2": "other day"},
    # Verified from Instructions_TUS_2024.pdf (Sec 3.6.14, 3.6.21, 3.6.22, FAQ 21)
    "Major_Activity_Flag": {"1": "major activity", "2": "minor activity"},
}

VERIFIED_MAJOR_ACTIVITY_CODE = "1"

# Official README_TUS_2024.docx (Section B: "Note for users"):
#   "MULT (10 bytes) = weight or multiplier (in two places of decimal) within a
#    stratum x substratum for state x sector (MLT)"
#   "For generating estimates based on data of all sub-rounds taken together,
#    apply final weight for estimates as follows: Final Weight = MLT/100"
INDIA_TUS_WEIGHT_MODES: Dict[str, str] = {
    "mult_div_100": (
        "Verified pooled all-sub-round weight per README_TUS_2024.docx: MULT / 100.0 (no NSC divisor)."
    ),
    "mult_raw": "Unscaled MULT (only for pre-divided exports).",
    "mult_div_100_nsc": "MULT / (100.0 * NSC) (NOT for pooled all-sub-round estimates per README).",
}


# ==============================================================================
# 3. ICATUS 2016 — 9 MAJOR ACTIVITY DIVISIONS (COMMON Y SPACE)
# ==============================================================================
ICATUS_DIVISIONS: Dict[int, str] = {
    1: "y1_employment",           # Employment and related activities
    2: "y2_own_use_goods",        # Production of goods for own final use
    3: "y3_unpaid_domestic",      # Unpaid domestic services for household/family
    4: "y4_unpaid_care",          # Unpaid caregiving services for household/family
    5: "y5_volunteer_trainee",    # Unpaid volunteer, trainee and other unpaid work
    6: "y6_learning",             # Learning
    7: "y7_socializing_comm",     # Socializing, community participation & religious practice
    8: "y8_culture_leisure",      # Culture, leisure, mass-media and sports practices
    9: "y9_self_care",            # Self-care and maintenance (sleep, eating, hygiene)
}
Y_COLS: List[str] = [ICATUS_DIVISIONS[i] for i in range(1, 10)]
SEQ_COLS: List[str] = [f"slot_{s:02d}" for s in range(48)]


# ==============================================================================
# 4. ATUS 2024 -> ICATUS 2016 CROSSWALK (BLS Coding Lexicon -> Divisions 1..9)
# ==============================================================================
def map_atus_code_to_icatus(code_str: str) -> int:
    """Map a 6-digit ATUS activity code (e.g. '010101' or 't010101') to ICATUS 1..9."""
    c = str(code_str).strip().lower().lstrip("t").zfill(6)
    major = c[:2]
    sub = c[:4]

    if major == "01":
        return 9
    if major == "02":
        return 3
    if major == "03":
        return 4
    if major == "04":
        return 5
    if major == "05":
        return 1
    if major == "06":
        return 6
    if major == "07":
        return 3
    if major == "08":
        return 9 if sub in {"0804", "0805"} else 3
    if major == "09":
        return 3
    if major == "10":
        return 7
    if major == "11":
        return 9
    if major == "12":
        return 7 if sub in {"1201", "1202"} else 8
    if major == "13":
        return 8
    if major == "14":
        return 7
    if major == "15":
        return 5
    if major == "16":
        return 7
    if major == "18":
        dest = c[2:4]
        dest_map = {
            "05": 1, "02": 3, "07": 3, "08": 3, "09": 3,
            "03": 4, "04": 5, "15": 5, "06": 6,
            "10": 7, "14": 7, "16": 7, "12": 8, "13": 8,
        }
        return dest_map.get(dest, 9)
    return 9


# ==============================================================================
# 5. SHARED I/O, FIXED-WIDTH PARSER, WEIGHTED QUANTILES & VALIDATION
# ==============================================================================
def clean_id(series: pd.Series) -> pd.Series:
    """Normalize numeric/string IDs cleanly (strips trailing '.0' and whitespace)."""
    return series.astype(str).str.strip().str.replace(r"\.0$", "", regex=True)


def clean_code_2d(series: pd.Series) -> pd.Series:
    """Normalize 2-digit NSS codes (e.g. '1' -> '01') while preserving blanks/NaN."""
    s = clean_id(series)
    return s.where(s.isin(["", "nan", "None", "<NA>"]), s.str.zfill(2))


def read_fixed_width_tus(path: Path, layout: List[FixedField], expected_bytes: int) -> pd.DataFrame:
    """
    Read an official MoSPI fixed-width .TXT file using exact 1-indexed byte positions
    from Data_Layout_TUS_2024.xlsx.
    """
    with open(path, "r", encoding="latin-1") as fh:
        first_line = fh.readline().rstrip("\r\n")
    if first_line and len(first_line) != expected_bytes:
        raise ValueError(
            f"{path.name}: expected {expected_bytes}-byte fixed-width records, "
            f"found {len(first_line)} bytes on line 1."
        )

    colspecs = [(start - 1, end) for _, start, end, _ in layout]
    names = [name for name, _, _, _ in layout]
    df = pd.read_fwf(
        path,
        colspecs=colspecs,
        names=names,
        dtype=str,
        keep_default_na=False,
        encoding="latin-1",
    )
    for name, _, _, kind in layout:
        df[name] = df[name].str.strip()
        if kind == "int":
            df[name] = pd.to_numeric(df[name], errors="coerce").astype("Int64")
        elif kind == "float":
            df[name] = pd.to_numeric(df[name], errors="coerce")
    return df


# String columns where leading zeros must be preserved when reading CSVs
INDIA_PER_STR_COLS = {
    "FSU_Serial_No", "Sample_HH_No", "Person_Serial_No", "Activity_Member_Serial_No",
    "Member_Serial_No", "NSS_Region", "District", "Highest_Education",
    "Principal_Activity_Status", "NIC_Industry_Code", "NIC_2008_2Digit",
    "Activity_Code_3Digit", "Major_Activity_Flag", "Unpaid_Paid_Status",
    "Time_From", "Time_To",
}


def read_tus_table(path: Path, layout: List[FixedField], expected_bytes: int) -> Tuple[pd.DataFrame, str]:
    """
    Read an entire India TUS table into memory (HH CSV, fixed-width .TXT, DTA, or Parquet).
    NOTE: Fixed-width .TXT, .DTA, and .PARQUET reads are non-chunked whole-file loads;
    for the 10.2M-row tus106PER.csv file, process_india_tus2024 uses the streaming
    chunked CSV path (_aggregate_india_per_csv_chunked) instead.
    """
    suf = path.suffix.lower()
    if suf == ".txt":
        return read_fixed_width_tus(path, layout, expected_bytes), f"fixed_width_{expected_bytes}B"
    if suf in {".csv", ".dat"}:
        str_hint_cols = INDIA_PER_STR_COLS | {
            "Land_Possessed", "Land_Possessed_Code", "Energy_Cooking", "Primary_Cooking_Energy",
        }
        header = pd.read_csv(path, nrows=0).columns
        dtype_map = {c: str for c in header if c in str_hint_cols}
        return pd.read_csv(path, dtype=dtype_map, low_memory=False), "csv"
    if suf == ".dta":
        return pd.read_stata(path, convert_categoricals=False), "stata"
    if suf == ".parquet":
        return pd.read_parquet(path), "parquet"
    raise ValueError(f"Unsupported file extension for {path}: {suf}")


def read_atus_table(path: Path) -> pd.DataFrame:
    """Read BLS ATUS CSV/DAT/TXT/DTA/Parquet file."""
    suf = path.suffix.lower()
    if suf in {".csv", ".dat", ".txt"}:
        return pd.read_csv(path, low_memory=False)
    if suf == ".dta":
        return pd.read_stata(path, convert_categoricals=False)
    if suf == ".parquet":
        return pd.read_parquet(path)
    raise ValueError(f"Unsupported file extension: {suf}")


def resolve_col(df: pd.DataFrame, candidates: List[str], required: bool = True) -> str:
    """Case-insensitive lookup across candidate column names."""
    lower_map = {c.lower(): c for c in df.columns}
    for cand in candidates:
        if cand.lower() in lower_map:
            return lower_map[cand.lower()]
    if required:
        raise KeyError(f"None of {candidates} found in columns: {list(df.columns)[:25]}...")
    return ""


def save_table(df: pd.DataFrame, base_path: Path) -> Path:
    """Save as Parquet if pyarrow/fastparquet is installed, else gzipped CSV."""
    try:
        out_p = base_path.with_suffix(".parquet")
        df.to_parquet(out_p, index=False)
        return out_p
    except ImportError:
        out_p = base_path.with_suffix(".csv.gz")
        df.to_csv(out_p, index=False, compression="gzip")
        return out_p


def weighted_quantiles(values: np.ndarray, weights: np.ndarray, q: int = 5) -> np.ndarray:
    """Assign each observation to survey-weighted quantile bins 0..q-1."""
    order = np.argsort(values, kind="mergesort")
    cum_w = np.cumsum(weights[order])
    cum_w /= cum_w[-1]
    bins_sorted = np.minimum((cum_w * q).astype(int), q - 1)
    inv_order = np.empty_like(order)
    inv_order[order] = np.arange(len(order))
    return bins_sorted[inv_order]


def parse_hhmm_to_min_since_4am(series: pd.Series) -> np.ndarray:
    """Parse 'HH:MM' diary timestamps to minutes elapsed since 04:00 AM ([0, 1440))."""
    s = series.astype(str).str.strip()
    parts = s.str.split(":", expand=True)
    mins = (
        pd.to_numeric(parts[0], errors="coerce").to_numpy() * 60
        + pd.to_numeric(parts[1], errors="coerce").to_numpy()
    )
    return (mins - 240) % 1440


def accumulate_slot_overlaps(
    slot_scores: np.ndarray,
    p_idx: np.ndarray,
    d_idx: np.ndarray,
    start_m: np.ndarray,
    raw_dur_min: np.ndarray,
    alloc_min: np.ndarray,
) -> None:
    """
    Accumulate overlap-weighted minutes into slot_scores (shape: [n_cap, 48, 9])
    across every 30-minute slot intersected by each episode, including wraparound
    across the 04:00-04:00 24-hour boundary.
    """
    valid = (
        np.isfinite(start_m)
        & np.isfinite(raw_dur_min)
        & np.isfinite(alloc_min)
        & (raw_dur_min > 0)
        & (raw_dur_min <= 1440.0)
        & (d_idx >= 0)
        & (d_idx < 9)
    )
    if not np.any(valid):
        return

    p_v = p_idx[valid]
    d_v = d_idx[valid]
    s_min = start_m[valid]
    e_unwrapped = s_min + raw_dur_min[valid]
    scale = alloc_min[valid] / raw_dur_min[valid]
    n_cap = slot_scores.shape[0]

    for s in range(48):
        s0 = float(s * 30)
        s1 = float((s + 1) * 30)
        ov = (
            np.maximum(0.0, np.minimum(e_unwrapped, s1) - np.maximum(s_min, s0))
            + np.maximum(0.0, np.minimum(e_unwrapped, 1440.0 + s1) - np.maximum(s_min, 1440.0 + s0))
        )
        hit = ov > 0
        if not np.any(hit):
            continue
        weights = ov[hit] * scale[hit]
        flat_idx = p_v[hit] * 9 + d_v[hit]
        inc = np.bincount(flat_idx, weights=weights, minlength=n_cap * 9).reshape(n_cap, 9)
        slot_scores[:, s, :] += inc.astype(slot_scores.dtype, copy=False)


def finalize_slot_sequence(slot_scores: np.ndarray, ordered_persons: pd.Index) -> pd.DataFrame:
    """
    Convert accumulated (n_persons, 48, 9) overlap-minute scores into integer
    ICATUS 1..9 slot sequence with deterministic lower-division tie-break and
    forward/backward fill for empty slots.
    """
    has_act = slot_scores.max(axis=2) > 0
    dom = np.where(has_act, np.argmax(slot_scores, axis=2) + 1, np.nan)
    y_seq = pd.DataFrame(dom, index=ordered_persons, columns=SEQ_COLS)
    y_seq.index.name = "person_id"
    return y_seq.ffill(axis=1).bfill(axis=1).fillna(9).astype(int)


def slot_score_dtype(slot_allocation: str) -> np.dtype:
    """
    Use float32 for major_only (integer-minute overlaps are exact in float32) and
    float64 for equal_split (avoids rounding drift on /3 or non-power-of-2 splits).
    """
    return np.float64 if slot_allocation == "equal_split" else np.float32


def build_overlap_slot_sequence(
    person_ids: pd.Series,
    icatus_divs: np.ndarray,
    start_m: np.ndarray,
    raw_dur_min: np.ndarray,
    alloc_min: np.ndarray,
    ordered_persons: pd.Index,
    slot_allocation: str = "major_only",
) -> pd.DataFrame:
    """
    In-memory wrapper for overlap-weighted 48-slot sequence construction
    (used by non-chunked .TXT/.DTA/.PARQUET paths).

    Dominant activity & tie-breaking rule:
      1. Pick the ICATUS division (1..9) with maximum overlap-weighted minutes in slot s.
      2. Exact ties are broken deterministically in favor of the lower ICATUS major
         division number (1 < 2 < ... < 9 via np.argmax).
      3. Any empty slot (0 overlap minutes, possible within +/- 30 min diary tolerance)
         is filled forward, then backward, with division 9 (self-care) as final fallback.
    """
    n_persons = len(ordered_persons)
    pid_to_idx = pd.Series(np.arange(n_persons, dtype=np.int64), index=ordered_persons)
    p_idx = person_ids.map(pid_to_idx).to_numpy(dtype=np.int64)
    d_idx = icatus_divs.astype(np.int64) - 1

    slot_scores = np.zeros((n_persons, 48, 9), dtype=slot_score_dtype(slot_allocation))
    accumulate_slot_overlaps(slot_scores, p_idx, d_idx, start_m, raw_dur_min, alloc_min)
    return finalize_slot_sequence(slot_scores, ordered_persons)


def compute_india_weights(df: pd.DataFrame, mult_col: str, nsc_col: str, weight_mode: str) -> np.ndarray:
    """
    Compute raw survey weights from stored MULT.
    Per README_TUS_2024.docx (Section B):
      - MULT has two implied decimal places.
      - For all sub-rounds pooled together: Final Weight = MLT / 100 (no NSC divisor).
    """
    mult = pd.to_numeric(df[mult_col], errors="coerce").values
    if weight_mode == "mult_div_100":
        return mult / 100.0
    if weight_mode == "mult_raw":
        return mult
    if weight_mode == "mult_div_100_nsc":
        nsc = pd.to_numeric(df[nsc_col], errors="coerce").replace(0, np.nan).values
        return mult / (100.0 * nsc)
    raise ValueError(f"Unknown weight_mode: {weight_mode!r}")


def validate_harmonized_output(
    df: pd.DataFrame,
    name: str,
    x_cols: List[str],
    extra_meta: Optional[Dict] = None,
) -> Dict:
    """Run strict mathematical & statistical assertions before saving Stage 1 output."""
    assert len(df) > 0, f"{name}: Empty dataframe!"
    assert "w_raw" in df.columns and "w_norm" in df.columns
    assert np.isfinite(df["w_raw"]).all() and (df["w_raw"] > 0).all(), f"{name}: Invalid survey weights!"
    assert abs(df["w_norm"].sum() - 1.0) < 1e-6, f"{name}: w_norm does not sum to 1!"

    y_sum = df[Y_COLS].sum(axis=1)
    max_dev = (y_sum - 1440.0).abs().max()
    assert max_dev < 1.5, f"{name}: Time budget violation! Max dev = {max_dev:.2f} min"

    cardinalities = {c: int(df[c].nunique(dropna=False)) for c in x_cols}
    h_max_bits = sum(math.log2(k) for k in cardinalities.values() if k > 1)
    h_marg_bits = 0.0
    for c in x_cols:
        p = df.groupby(c, dropna=False)["w_norm"].sum().values
        p = p[p > 0]
        h_marg_bits += float(-np.sum(p * np.log2(p)))

    weighted_means = {col: float(np.sum(df[col].values * df["w_norm"].values)) for col in Y_COLS}

    meta = {
        "dataset": name,
        "n_respondents": int(len(df)),
        "x_columns": x_cols,
        "x_cardinalities": cardinalities,
        "N_raw_log10": round(h_max_bits * math.log10(2), 4),
        "H_max_bits": round(h_max_bits, 4),
        "H_indep_marginal_bits": round(h_marg_bits, 4),
        "max_time_budget_dev_min": round(float(max_dev), 4),
        "weighted_mean_minutes": {k: round(v, 2) for k, v in weighted_means.items()},
    }
    if extra_meta:
        meta.update(extra_meta)
    return meta


# ==============================================================================
# 6. INDIA TUS 2024 INGESTION & HARMONIZATION
# ==============================================================================
def _resolve_india_per_cols(df_cols_like: pd.DataFrame) -> Dict[str, str]:
    """Resolve required and optional PER column names using INDIA_PER_COL_ALIASES."""
    pno_p = resolve_col(df_cols_like, INDIA_PER_COL_ALIASES["Person_Serial_No"])
    act_pno_p = resolve_col(df_cols_like, INDIA_PER_COL_ALIASES["Activity_Member_Serial_No"], required=False)
    return {
        "fsu": resolve_col(df_cols_like, INDIA_PER_COL_ALIASES["FSU_Serial_No"]),
        "hhno": resolve_col(df_cols_like, INDIA_PER_COL_ALIASES["Sample_HH_No"]),
        "pno": pno_p if pno_p else act_pno_p,
        "mult": resolve_col(df_cols_like, INDIA_PER_COL_ALIASES["MULT"]),
        "nsc": resolve_col(df_cols_like, INDIA_PER_COL_ALIASES["NSC"]),
        "act": resolve_col(df_cols_like, INDIA_PER_COL_ALIASES["Activity_Code_3Digit"]),
        "t_from": resolve_col(df_cols_like, INDIA_PER_COL_ALIASES["Time_From"]),
        "t_to": resolve_col(df_cols_like, INDIA_PER_COL_ALIASES["Time_To"]),
        "major": resolve_col(df_cols_like, INDIA_PER_COL_ALIASES["Major_Activity_Flag"], required=False),
        "age": resolve_col(df_cols_like, INDIA_PER_COL_ALIASES["Age"]),
        "sex": resolve_col(df_cols_like, INDIA_PER_COL_ALIASES["Gender"]),
        "marital": resolve_col(df_cols_like, INDIA_PER_COL_ALIASES["Marital_Status"]),
        "edu": resolve_col(df_cols_like, INDIA_PER_COL_ALIASES["Highest_Education"]),
        "emp": resolve_col(df_cols_like, INDIA_PER_COL_ALIASES["Principal_Activity_Status"]),
        "nic": resolve_col(df_cols_like, INDIA_PER_COL_ALIASES["NIC_2008_2Digit"], required=False),
        "relh": resolve_col(df_cols_like, INDIA_PER_COL_ALIASES["Relation_to_Head"], required=False),
        "day": resolve_col(df_cols_like, INDIA_PER_COL_ALIASES["Day_of_Week"], required=False),
        "tday": resolve_col(df_cols_like, INDIA_PER_COL_ALIASES["Type_of_Day"], required=False),
    }


def _aggregate_india_per_csv_chunked(
    per_path: Path,
    slot_allocation: str,
    major_flag_value: str,
    include_seq: bool,
    chunksize: int,
) -> Tuple[pd.DataFrame, pd.DataFrame, Optional[pd.DataFrame], Dict[str, str], str]:
    """
    Stream tus106PER.csv in chunks reading only required columns (usecols),
    retaining only person-level demographics/weights and compact numpy accumulators
    for Y_alloc (n_persons x 9 float64) and overlap-weighted Y_seq (n_persons x 48 x 9,
    float32 for major_only or float64 for equal_split).
    """
    header_df = pd.read_csv(per_path, nrows=0)
    pcols = _resolve_india_per_cols(header_df)
    if slot_allocation == "major_only" and not pcols["major"]:
        raise KeyError("Major_Activity_Flag column is required for slot_allocation='major_only'.")

    # Deduplicate physical column names while preserving order
    usecols = list(dict.fromkeys(c for c in pcols.values() if c))
    dtype_map = {c: str for c in usecols if c in INDIA_PER_STR_COLS}

    demo_keep_src = [
        pcols["age"], pcols["sex"], pcols["marital"], pcols["edu"], pcols["emp"],
        pcols["nsc"], pcols["mult"],
    ] + [pcols[k] for k in ("nic", "relh", "day", "tday") if pcols[k]]
    demo_keep_src = list(dict.fromkeys(demo_keep_src))

    cap = 65_536
    n_persons = 0
    pid_to_idx: Dict[str, int] = {}
    ordered_pids: List[str] = []
    score_dtype = slot_score_dtype(slot_allocation)
    y_alloc_arr = np.zeros((cap, 9), dtype=np.float64)
    slot_scores_arr = np.zeros((cap, 48, 9), dtype=score_dtype) if include_seq else None
    demo_chunks: List[pd.DataFrame] = []

    def _grow_arrays(min_needed: int) -> None:
        nonlocal cap, y_alloc_arr, slot_scores_arr
        new_cap = cap
        while new_cap < min_needed:
            new_cap *= 2
        new_y = np.zeros((new_cap, 9), dtype=np.float64)
        new_y[:n_persons] = y_alloc_arr[:n_persons]
        y_alloc_arr = new_y
        if slot_scores_arr is not None:
            new_s = np.zeros((new_cap, 48, 9), dtype=score_dtype)
            new_s[:n_persons] = slot_scores_arr[:n_persons]
            slot_scores_arr = new_s
        cap = new_cap

    def _process_chunk(chunk: pd.DataFrame) -> None:
        nonlocal n_persons
        if chunk.empty:
            return
        icatus_div = pd.to_numeric(
            clean_id(chunk[pcols["act"]]).str.zfill(3).str[0], errors="coerce"
        )
        valid_div = icatus_div.between(1, 9)
        if not valid_div.any():
            return
        c_valid = chunk.loc[valid_div].copy()
        c_valid["icatus_div"] = icatus_div.loc[valid_div].astype(int)

        if "person_id" not in c_valid.columns:
            c_valid["hh_id"] = (
                clean_id(c_valid[pcols["fsu"]]).str.zfill(5)
                + "_"
                + clean_id(c_valid[pcols["hhno"]]).str.zfill(2)
            )
            c_valid["person_id"] = c_valid["hh_id"] + "_" + clean_id(c_valid[pcols["pno"]]).str.zfill(3)

        # Register newly seen persons & store one demographic row per unique person
        first_seen = c_valid.drop_duplicates("person_id")
        new_pids = [pid for pid in first_seen["person_id"] if pid not in pid_to_idx]
        if new_pids:
            if n_persons + len(new_pids) > cap:
                _grow_arrays(n_persons + len(new_pids))
            for pid in new_pids:
                pid_to_idx[pid] = n_persons
                ordered_pids.append(pid)
                n_persons += 1
            demo_chunks.append(
                first_seen[first_seen["person_id"].isin(new_pids)][
                    ["person_id", "hh_id"] + demo_keep_src
                ].copy()
            )

        if slot_allocation == "major_only":
            act_c = c_valid[clean_id(c_valid[pcols["major"]]) == str(major_flag_value)]
            if act_c.empty:
                return
            start_m = parse_hhmm_to_min_since_4am(act_c[pcols["t_from"]]).astype(float)
            end_m = parse_hhmm_to_min_since_4am(act_c[pcols["t_to"]]).astype(float)
            raw_dur = np.where(end_m > start_m, end_m - start_m, (1440.0 - start_m) + end_m)
            alloc_min = raw_dur
        else:
            counts = c_valid.groupby(["person_id", pcols["t_from"], pcols["t_to"]])[pcols["act"]].transform("count").to_numpy(dtype=np.float64)
            act_c = c_valid
            start_m = parse_hhmm_to_min_since_4am(act_c[pcols["t_from"]]).astype(float)
            end_m = parse_hhmm_to_min_since_4am(act_c[pcols["t_to"]]).astype(float)
            raw_dur = np.where(end_m > start_m, end_m - start_m, (1440.0 - start_m) + end_m)
            alloc_min = raw_dur / counts

        p_idx = act_c["person_id"].map(pid_to_idx).to_numpy(dtype=np.int64)
        d_idx = act_c["icatus_div"].to_numpy(dtype=np.int64) - 1

        valid_dur = np.isfinite(alloc_min) & (alloc_min > 0)
        if np.any(valid_dur):
            flat_alloc = p_idx[valid_dur] * 9 + d_idx[valid_dur]
            inc_alloc = np.bincount(flat_alloc, weights=alloc_min[valid_dur], minlength=n_persons * 9).reshape(n_persons, 9)
            y_alloc_arr[:n_persons] += inc_alloc

        if slot_scores_arr is not None:
            accumulate_slot_overlaps(slot_scores_arr[:n_persons], p_idx, d_idx, start_m, raw_dur, alloc_min)

    carry_df: Optional[pd.DataFrame] = None
    closed_pids: set = set()
    reader = pd.read_csv(
        per_path,
        usecols=usecols,
        dtype=dtype_map,
        chunksize=chunksize,
        low_memory=False,
    )
    for raw_chunk in reader:
        if raw_chunk.empty:
            continue
        if slot_allocation == "equal_split":
            raw_chunk["hh_id"] = (
                clean_id(raw_chunk[pcols["fsu"]]).str.zfill(5)
                + "_"
                + clean_id(raw_chunk[pcols["hhno"]]).str.zfill(2)
            )
            raw_chunk["person_id"] = raw_chunk["hh_id"] + "_" + clean_id(raw_chunk[pcols["pno"]]).str.zfill(3)
            if carry_df is not None and not carry_df.empty:
                raw_chunk = pd.concat([carry_df, raw_chunk], ignore_index=True)
            reopened = closed_pids.intersection(raw_chunk["person_id"].unique())
            if reopened:
                raise RuntimeError(
                    "equal_split chunked streaming requires tus106PER.csv rows for each person_id "
                    "to be contiguous across chunk boundaries; non-contiguous person_id detected."
                )
            tail_pid = raw_chunk["person_id"].iloc[-1]
            tail_mask = raw_chunk["person_id"] == tail_pid
            carry_df = raw_chunk.loc[tail_mask].copy()
            body = raw_chunk.loc[~tail_mask]
            if not body.empty:
                closed_pids.update(body["person_id"].unique())
                _process_chunk(body)
        else:
            _process_chunk(raw_chunk)

    if carry_df is not None and not carry_df.empty:
        _process_chunk(carry_df)

    assert n_persons > 0 and len(demo_chunks) > 0, "India TUS PER file produced 0 valid activity rows!"
    person_tot = y_alloc_arr[:n_persons].sum(axis=1)
    valid_mask = (person_tot >= 1410.0) & (person_tot <= 1470.0)
    assert np.any(valid_mask), "No complete India TUS 24-hour diaries (1410..1470 min) found!"
    valid_pids = pd.Index([pid for pid, keep in zip(ordered_pids, valid_mask) if keep], name="person_id")

    y_vals = y_alloc_arr[:n_persons][valid_mask]
    y_vals = (y_vals / y_vals.sum(axis=1, keepdims=True)) * 1440.0
    y_alloc = pd.DataFrame(y_vals, index=valid_pids, columns=Y_COLS)

    y_seq = None
    if slot_scores_arr is not None:
        y_seq = finalize_slot_sequence(slot_scores_arr[:n_persons][valid_mask], valid_pids)

    del y_alloc_arr, slot_scores_arr

    per_demo = pd.concat(demo_chunks, ignore_index=True)
    per_demo = per_demo[per_demo["person_id"].isin(valid_pids)].drop_duplicates("person_id").copy()
    mode_desc = f"chunked_csv (chunksize={chunksize}, usecols={len(usecols)})"
    return per_demo, y_alloc, y_seq, pcols, mode_desc


def _aggregate_india_per_in_memory(
    per_path: Path,
    slot_allocation: str,
    major_flag_value: str,
    include_seq: bool,
) -> Tuple[pd.DataFrame, pd.DataFrame, Optional[pd.DataFrame], Dict[str, str], str]:
    """
    Non-chunked whole-file path for fixed-width TUS106PER.TXT, Stata .DTA, or Parquet.
    """
    per, per_fmt = read_tus_table(per_path, TUS106PER_LAYOUT, TUS106PER_RECORD_BYTES)
    pcols = _resolve_india_per_cols(per)

    per["hh_id"] = clean_id(per[pcols["fsu"]]).str.zfill(5) + "_" + clean_id(per[pcols["hhno"]]).str.zfill(2)
    per["person_id"] = per["hh_id"] + "_" + clean_id(per[pcols["pno"]]).str.zfill(3)

    per["icatus_div"] = pd.to_numeric(
        clean_id(per[pcols["act"]]).str.zfill(3).str[0], errors="coerce"
    )
    per = per[per["icatus_div"].between(1, 9)].copy()
    per["icatus_div"] = per["icatus_div"].astype(int)

    start_m = parse_hhmm_to_min_since_4am(per[pcols["t_from"]]).astype(float)
    end_m = parse_hhmm_to_min_since_4am(per[pcols["t_to"]]).astype(float)
    dur = np.where(end_m > start_m, end_m - start_m, (1440.0 - start_m) + end_m)
    per["start_m"] = start_m
    per["raw_dur_min"] = dur

    if slot_allocation == "major_only":
        if not pcols["major"]:
            raise KeyError("Major_Activity_Flag column is required for slot_allocation='major_only'.")
        act_df = per[clean_id(per[pcols["major"]]) == str(major_flag_value)].copy()
        act_df["alloc_min"] = act_df["raw_dur_min"]
    else:
        counts = per.groupby(["person_id", pcols["t_from"], pcols["t_to"]])[pcols["act"]].transform("count")
        act_df = per.copy()
        act_df["alloc_min"] = act_df["raw_dur_min"] / counts

    person_tot = act_df.groupby("person_id")["alloc_min"].sum()
    valid_persons = person_tot[(person_tot >= 1410) & (person_tot <= 1470)].index
    act_df = act_df[act_df["person_id"].isin(valid_persons)].copy()

    y_alloc = (
        act_df.pivot_table(
            index="person_id",
            columns="icatus_div",
            values="alloc_min",
            aggfunc="sum",
            fill_value=0.0,
        )
        .reindex(columns=range(1, 10), fill_value=0.0)
    )
    y_alloc.columns = Y_COLS
    y_alloc = y_alloc.div(y_alloc.sum(axis=1), axis=0) * 1440.0

    y_seq = None
    if include_seq:
        y_seq = build_overlap_slot_sequence(
            person_ids=act_df["person_id"],
            icatus_divs=act_df["icatus_div"].to_numpy(),
            start_m=act_df["start_m"].to_numpy(),
            raw_dur_min=act_df["raw_dur_min"].to_numpy(),
            alloc_min=act_df["alloc_min"].to_numpy(),
            ordered_persons=y_alloc.index,
            slot_allocation=slot_allocation,
        )

    per_keep = [
        "person_id", "hh_id", pcols["age"], pcols["sex"], pcols["marital"],
        pcols["edu"], pcols["emp"], pcols["nsc"], pcols["mult"],
    ] + [pcols[k] for k in ("nic", "relh", "day", "tday") if pcols[k]]
    per_keep = list(dict.fromkeys(per_keep))
    per_demo = per.drop_duplicates("person_id")[per_keep].copy()
    return per_demo, y_alloc, y_seq, pcols, f"in_memory_non_chunked ({per_fmt})"


def process_india_tus2024(
    hh_path: Path,
    per_path: Path,
    out_dir: Path,
    slot_allocation: str = "major_only",
    weight_mode: str = "mult_div_100",
    major_flag_value: str = VERIFIED_MAJOR_ACTIVITY_CODE,
    include_seq: bool = True,
    chunksize: int = 200_000,
    out_prefix: str = "india_tus2024",
) -> Tuple[pd.DataFrame, Dict]:
    """
    Process MoSPI India Time Use Survey 2024 (tus106HH.csv + tus106PER.csv, or .TXT/.DTA).

    Memory & format behavior:
      - CSV/DAT PER inputs (10.2M rows) use streaming chunked ingestion with usecols
        (_aggregate_india_per_csv_chunked) so peak RAM stays well within a 16 GB machine.
      - Fixed-width .TXT, Stata .DTA, and Parquet PER inputs use the explicit
        whole-file reader (_aggregate_india_per_in_memory) and are not chunked.

    Verified metadata grounding:
      - Layout (Data_Layout_TUS_2024.xlsx) & CSV headers: join key is (FSU_Serial_No, Sample_HH_No).
        There is no Second_Stage_Stratum column in TUS 2024.
      - State code: bytes 17-19 hold 3-digit NSS_Region, whose first 2 digits give State/UT
        code per README_TUS_2024.docx and Sheet 'State code' (01..37).
      - Expenditure: Monthly_Exp_E_Total / UMCE is household total [A+B+C+(D+E)/12];
        per-capita expenditure is derived explicitly as UMCE / Household_Size.
      - Weighting (README_TUS_2024.docx, Section B): MULT has 2 implied decimals;
        pooled all-sub-round final weight = MULT / 100.0 (no NSC divisor).
      - Major activity flag (Instructions_TUS_2024.pdf Sec 3.6.14 / 3.6.21): '1'=major, '2'=minor.
    """
    hh, hh_fmt = read_tus_table(hh_path, TUS106HH_LAYOUT, TUS106HH_RECORD_BYTES)
    fsu_h = resolve_col(hh, INDIA_HH_COL_ALIASES["FSU_Serial_No"])
    hhno_h = resolve_col(hh, INDIA_HH_COL_ALIASES["Sample_HH_No"])
    hh["hh_id"] = clean_id(hh[fsu_h]).str.zfill(5) + "_" + clean_id(hh[hhno_h]).str.zfill(2)

    if per_path.suffix.lower() in {".csv", ".dat"}:
        per_demo, y_alloc, y_seq, pcols, per_ingestion_mode = _aggregate_india_per_csv_chunked(
            per_path=per_path,
            slot_allocation=slot_allocation,
            major_flag_value=major_flag_value,
            include_seq=include_seq,
            chunksize=chunksize,
        )
        per_fmt = "csv"
    else:
        per_demo, y_alloc, y_seq, pcols, per_ingestion_mode = _aggregate_india_per_in_memory(
            per_path=per_path,
            slot_allocation=slot_allocation,
            major_flag_value=major_flag_value,
            include_seq=include_seq,
        )
        per_fmt = per_path.suffix.lower().lstrip(".")

    age_c = pcols["age"]
    sex_c = pcols["sex"]
    mar_c = pcols["marital"]
    edu_c = pcols["edu"]
    emp_c = pcols["emp"]
    nic_c = pcols["nic"]
    relh_c = pcols["relh"]
    day_c = pcols["day"]
    tday_c = pcols["tday"]
    nsc_col = pcols["nsc"]
    mult_col = pcols["mult"]

    # Household-level X fields (Block 1 + Block 4 of Schedule 10.6)
    sec_c = resolve_col(hh, INDIA_HH_COL_ALIASES["Sector"])
    reg_c = resolve_col(hh, INDIA_HH_COL_ALIASES["NSS_Region"])
    dist_c = resolve_col(hh, INDIA_HH_COL_ALIASES["District"], required=False)
    sg_c = resolve_col(hh, INDIA_HH_COL_ALIASES["Social_Group"])
    rel_c = resolve_col(hh, INDIA_HH_COL_ALIASES["Religion"])
    hsz_c = resolve_col(hh, INDIA_HH_COL_ALIASES["HH_Size"])
    land_c = resolve_col(hh, INDIA_HH_COL_ALIASES["Land_Possessed_Code"], required=False)
    umce_c = resolve_col(hh, INDIA_HH_COL_ALIASES["UMCE"])
    fuel_c = resolve_col(hh, INDIA_HH_COL_ALIASES["Primary_Cooking_Energy"], required=False)
    light_c = resolve_col(hh, INDIA_HH_COL_ALIASES["Primary_Lighting_Energy"], required=False)
    wash_c = resolve_col(hh, INDIA_HH_COL_ALIASES["Washing_Clothes_Type"], required=False)
    sweep_c = resolve_col(hh, INDIA_HH_COL_ALIASES["Sweeping_Floor_Type"], required=False)
    dwell_c = resolve_col(hh, INDIA_HH_COL_ALIASES["Dwelling_Unit"], required=False)
    dwell_str_c = resolve_col(hh, INDIA_HH_COL_ALIASES["Dwelling_Structure_Type"], required=False)
    care_need_c = resolve_col(hh, INDIA_HH_COL_ALIASES["Member_Needs_Special_Care"], required=False)
    care_avail_c = resolve_col(hh, INDIA_HH_COL_ALIASES["Caregiver_Available"], required=False)

    hh_keep = ["hh_id", sec_c, reg_c, sg_c, rel_c, hsz_c, umce_c]
    for opt_c in (
        dist_c, land_c, fuel_c, light_c, wash_c, sweep_c,
        dwell_c, dwell_str_c, care_need_c, care_avail_c,
    ):
        if opt_c:
            hh_keep.append(opt_c)
    hh_sub = hh.drop_duplicates("hh_id")[hh_keep].copy()
    hh_survey_counts = (
        hh["Survey_Code"].astype(str).str.strip().value_counts().to_dict()
        if "Survey_Code" in hh.columns else {}
    )
    n_raw_hh_rows = int(len(hh))
    n_raw_hh_unique = int(hh["hh_id"].nunique())

    merged = (
        per_demo.merge(hh_sub, on="hh_id", how="inner")
        .merge(y_alloc.reset_index(), on="person_id", how="inner")
    )
    if y_seq is not None:
        merged = merged.merge(y_seq.reset_index(), on="person_id", how="inner")
    assert len(merged) > 0, "India TUS merge produced 0 rows — check (FSU_Serial_No, Sample_HH_No) keys!"

    w_raw = compute_india_weights(merged, mult_col, nsc_col, weight_mode)
    valid_w = np.isfinite(w_raw) & (w_raw > 0)
    merged = merged[valid_w].copy().reset_index(drop=True)
    w_raw = w_raw[valid_w]

    out = pd.DataFrame(index=merged.index)
    out["person_id"] = merged["person_id"]
    out["x_age_band"] = pd.cut(
        pd.to_numeric(merged[age_c], errors="coerce"),
        bins=[5, 12, 17, 25, 44, 64, 150],
        labels=["6-12", "13-17", "18-25", "26-44", "45-64", "65+"],
    ).astype(str)
    out["x_sex_code"] = clean_id(merged[sex_c])
    out["x_sector_code"] = clean_id(merged[sec_c])

    reg_str = clean_id(merged[reg_c]).str.zfill(3)
    out["x_nss_region_code"] = reg_str
    out["x_state_code"] = reg_str.str[:2]
    if dist_c:
        out["x_district_code"] = clean_code_2d(merged[dist_c])

    out["x_social_group_code"] = clean_id(merged[sg_c])
    out["x_religion_code"] = clean_id(merged[rel_c])
    out["x_marital_code"] = clean_id(merged[mar_c])
    out["x_education_code"] = clean_code_2d(merged[edu_c])
    out["x_employment_code"] = clean_code_2d(merged[emp_c])
    if nic_c:
        out["x_nic_2digit_code"] = clean_code_2d(merged[nic_c])
    if relh_c:
        out["x_relation_head_code"] = clean_id(merged[relh_c])

    hh_size_num = pd.to_numeric(merged[hsz_c], errors="coerce")
    out["x_hh_size_band"] = pd.cut(
        hh_size_num,
        bins=[0, 1, 2, 4, 6, 100],
        labels=["1", "2", "3-4", "5-6", "7+"],
    ).astype(str)

    # Derived per-capita expenditure (Monthly_Exp_E_Total / Household_Size)
    umce_num = pd.to_numeric(merged[umce_c], errors="coerce")
    umpce_est = (umce_num / hh_size_num.replace(0, np.nan)).fillna(-1.0).values
    q_idx = weighted_quantiles(umpce_est, w_raw, q=5)
    q_labels = np.array(["Q1_Lowest", "Q2", "Q3", "Q4", "Q5_Highest"])
    out["x_umpce_quintile"] = q_labels[q_idx]

    optional_code_cols = [
        (land_c, "x_land_possessed_code", True),
        (fuel_c, "x_cooking_fuel_code", True),
        (light_c, "x_lighting_fuel_code", False),
        (wash_c, "x_clothes_washing_code", False),
        (sweep_c, "x_floor_sweeping_code", False),
        (dwell_c, "x_dwelling_unit_code", False),
        (dwell_str_c, "x_dwelling_structure_code", False),
        (care_need_c, "x_special_care_need_code", False),
        (care_avail_c, "x_caregiver_avail_code", False),
        (day_c, "x_diary_day_code", False),
        (tday_c, "x_type_of_day_code", False),
    ]
    for src_c, dst_c, two_digit in optional_code_cols:
        if src_c:
            out[dst_c] = clean_code_2d(merged[src_c]) if two_digit else clean_id(merged[src_c])

    out["raw_NSC"] = pd.to_numeric(merged[nsc_col], errors="coerce").values
    out["raw_MULT"] = pd.to_numeric(merged[mult_col], errors="coerce").values
    out["aux_age_years"] = pd.to_numeric(merged[age_c], errors="coerce").values
    out["aux_hh_size_int"] = hh_size_num.values
    out["aux_umpce_val"] = umpce_est
    out["w_raw"] = w_raw
    out["w_norm"] = w_raw / w_raw.sum()

    for col in Y_COLS:
        out[col] = merged[col].values
    if include_seq and y_seq is not None:
        for col in SEQ_COLS:
            out[col] = merged[col].values

    x_cols = [c for c in out.columns if c.startswith("x_")]
    unresolved_codes = [k for k, v in INDIA_TUS_VALUE_MAPPINGS.items() if v is None]
    out_hh_count = int(out["person_id"].str.rsplit("_", n=1, expand=True)[0].nunique())
    meta = validate_harmonized_output(
        out,
        "India_TUS_2024",
        x_cols,
        extra_meta={
            "n_raw_hh_rows": n_raw_hh_rows,
            "n_raw_hh_unique": n_raw_hh_unique,
            "hh_survey_code_counts": hh_survey_counts,
            "n_analytic_households": out_hh_count,
            "hh_input_format": hh_fmt,
            "per_input_format": per_fmt,
            "per_ingestion_mode": per_ingestion_mode,
            "weight_mode_used": weight_mode,
            "slot_allocation": slot_allocation,
            "major_flag_value_used": major_flag_value,
            "unresolved_value_codebooks": unresolved_codes,
        },
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    save_table(out, out_dir / f"{out_prefix}_harmonized")
    with open(out_dir / f"{out_prefix}_meta.json", "w") as f:
        json.dump(meta, f, indent=2)
    return out, meta


# ==============================================================================
# 7. US ATUS 2024 & POOLED 2003-2025 INGESTION & HARMONIZATION
# ==============================================================================
def _bin_yhh_child(val: pd.Series) -> pd.Series:
    num = pd.to_numeric(val, errors="coerce")
    out = np.where(
        num < 0, "-1_no_hh_child",
        np.where(num <= 4, "0-4",
                 np.where(num <= 12, "5-12", "13-17")),
    )
    return pd.Series(out, index=val.index).astype(str)


def _bin_nchild(val: pd.Series) -> pd.Series:
    num = pd.to_numeric(val, errors="coerce")
    out = np.where(
        num <= 0, "0",
        np.where(num == 1, "1",
                 np.where(num == 2, "2", "3+")),
    )
    return pd.Series(out, index=val.index).astype(str)


def _harmonize_ptdtrace_6cat(val: pd.Series) -> pd.Series:
    """
    Collapse BLS PTDTRACE (21 codes 2003-2011; 26 codes 2012-2025) to the 6
    categories strictly comparable across all 2003-2025 waves:
      1=White only, 2=Black only, 3=AIAN only, 4=Asian only, 5=NHPI only, 6=Multiracial (6+).
    """
    num = pd.to_numeric(val, errors="coerce")
    out = np.where(
        num < 0, "__NA__",
        np.where(num.isin([1, 2, 3, 4, 5]), num.astype(int).astype(str), "6_multi"),
    )
    return pd.Series(out, index=val.index).astype(str)


def _compute_atus_icatus_y(summ: pd.DataFrame) -> Tuple[pd.DataFrame, np.ndarray]:
    """Sum ATUS tXXXXXX columns into ICATUS 1..9 while separately auditing t50* data codes."""
    t_cols = [c for c in summ.columns if c.startswith("t") and len(c) == 7 and c[1:].isdigit()]
    icatus_buckets = {col: np.zeros(len(summ), dtype=float) for col in Y_COLS}
    t50_min = np.zeros(len(summ), dtype=float)
    for tc in t_cols:
        if tc.startswith("t50"):
            t50_min += summ[tc].fillna(0.0).values
        div = map_atus_code_to_icatus(tc)
        icatus_buckets[ICATUS_DIVISIONS[div]] += summ[tc].fillna(0.0).values
    y_df = pd.DataFrame(icatus_buckets)
    y_df["TUCASEID"] = summ["TUCASEID"].values
    return y_df, t50_min


def _save_repwgts_npz(
    wgts_path: Path,
    ordered_caseids: pd.Series,
    out_npz: Path,
    prefix: str,
) -> Dict:
    """Align 160 BLS replicate weights (FINLWGT001..160 or TUFNWGTP001..160) to ordered TUCASEID."""
    if not wgts_path.exists():
        return {"present": False}
    hdr = pd.read_csv(wgts_path, nrows=0).columns.tolist()
    rep_cols = [c for c in hdr if c.upper().startswith(prefix.upper())]
    assert len(rep_cols) == 160, f"Expected 160 replicate columns starting with {prefix}, found {len(rep_cols)}"
    wdf = pd.read_csv(wgts_path, usecols=["TUCASEID"] + rep_cols, low_memory=False)
    wdf["TUCASEID"] = clean_id(wdf["TUCASEID"])
    wdf = wdf.drop_duplicates("TUCASEID").set_index("TUCASEID")
    aligned = wdf.reindex(ordered_caseids.values)
    mat = aligned[rep_cols].to_numpy(dtype=np.float32)
    valid_rows = np.isfinite(mat).all(axis=1) & (mat.sum(axis=1) > 0)
    out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_npz,
        tucaseid=ordered_caseids.to_numpy(dtype=str),
        rep_weights=mat,
        valid_rep_row=valid_rows,
    )
    return {
        "present": True,
        "path": str(out_npz),
        "n_rep": len(rep_cols),
        "n_valid_rep_rows": int(valid_rows.sum()),
        "n_missing_rep_rows": int((~valid_rows).sum()),
    }


def process_us_atus2024(atus_dir: Path, out_dir: Path) -> Tuple[pd.DataFrame, Dict]:
    """
    Process BLS ATUS 2024 microdata files:
      - atusresp_2024.dat (respondent labor/family/industry & weight TUFINLWGT)
      - atuscps_2024.dat  (CPS household/geography demographics, TULINENO == 1)
      - atussum_2024.dat  (person-level minute totals t010101..t509999)
      - atuswgts_2024.dat (160 Fay-modified SDR replicate weights FINLWGT001..160)
    """
    resp = read_atus_table(atus_dir / "atusresp_2024.dat")
    cps = read_atus_table(atus_dir / "atuscps_2024.dat")
    summ = read_atus_table(atus_dir / "atussum_2024.dat")

    for df_tmp in (resp, cps, summ):
        df_tmp["TUCASEID"] = clean_id(df_tmp["TUCASEID"])

    cps_r = cps[cps["TULINENO"] == 1].drop_duplicates("TUCASEID").copy()
    y_df, t50_min = _compute_atus_icatus_y(summ)
    y_df["t50_unclassified_min"] = t50_min

    # Avoid duplicate column collisions while pulling extra respondent/CPS columns
    cps_keep = [
        c for c in ["TUCASEID", "GEREG", "GEDIV", "GTMETSTA", "HEFAMINC", "HETENURE", "PEMARITL", "PEEDUCA", "HRNUMHOU"]
        if c in cps_r.columns
    ]
    resp_keep = [
        c for c in ["TUCASEID", "TRMJIND1", "TRMJOCC1", "TRDTIND1", "TRDTOCC1", "TUYEAR", "TUMONTH"]
        if c in resp.columns
    ]
    merged = (
        summ.merge(cps_r[cps_keep], on="TUCASEID", how="inner", suffixes=("", "_cps"))
        .merge(resp.drop_duplicates("TUCASEID")[resp_keep], on="TUCASEID", how="inner", suffixes=("", "_resp"))
        .merge(y_df, on="TUCASEID", how="inner")
    )
    assert len(merged) > 0, "US ATUS 2024 merge produced 0 rows!"

    w_col = resolve_col(merged, ["TUFINLWGT", "TUFNWGTP", "TU20FWGT"])
    w_raw = pd.to_numeric(merged[w_col], errors="coerce")
    valid_w = np.isfinite(w_raw) & (w_raw > 0)
    merged = merged[valid_w].copy().reset_index(drop=True)
    w_raw = w_raw[valid_w].values

    # Normalize possibly suffixed CPS/sum columns safely
    metro_col = resolve_col(merged, ["GTMETSTA", "GTMETSTA_cps", "GEMETSTA"])
    mar_col = resolve_col(merged, ["PEMARITL", "PEMARITL_cps"])
    edu_col = resolve_col(merged, ["PEEDUCA", "PEEDUCA_cps"])
    hsz_col = resolve_col(merged, ["HRNUMHOU", "HRNUMHOU_cps"])

    out = pd.DataFrame(index=merged.index)
    out["person_id"] = merged["TUCASEID"]
    out["x_age_band"] = pd.cut(
        pd.to_numeric(merged["TEAGE"], errors="coerce"),
        bins=[14, 17, 25, 44, 64, 150],
        labels=["15-17", "18-25", "26-44", "45-64", "65+"],
    ).astype(str)
    out["x_sex_code"] = clean_id(merged["TESEX"])
    out["x_race_code"] = clean_id(merged["PTDTRACE"])
    out["x_race_6cat"] = _harmonize_ptdtrace_6cat(merged["PTDTRACE"])
    out["x_hispanic_code"] = clean_id(merged["PEHSPNON"])
    out["x_region_code"] = clean_id(merged["GEREG"])
    out["x_division_code"] = clean_id(merged["GEDIV"])
    out["x_metro_code"] = clean_id(merged[metro_col])
    out["x_marital_code"] = clean_id(merged[mar_col])
    out["x_education_code"] = clean_id(merged[edu_col])
    out["x_school_enrolled_code"] = clean_id(merged["TESCHENR"])
    out["x_school_level_code"] = clean_id(merged["TESCHLVL"])
    out["x_employment_code"] = clean_id(merged["TELFS"])
    out["x_ft_pt_code"] = clean_id(merged["TRDPFTPT"])
    out["x_multi_job_code"] = clean_id(merged["TEMJOT"])
    out["x_major_ind_code"] = clean_id(merged["TRMJIND1"])
    out["x_spouse_present_code"] = clean_id(merged["TRSPPRES"])
    out["x_spouse_emp_code"] = clean_id(merged["TESPEMPNOT"])
    out["x_hh_size_band"] = pd.cut(
        pd.to_numeric(merged[hsz_col], errors="coerce"),
        bins=[0, 1, 2, 4, 6, 100],
        labels=["1", "2", "3-4", "5-6", "7+"],
    ).astype(str)
    out["x_nchild_band"] = _bin_nchild(merged["TRCHILDNUM"])
    out["x_yhh_child_code"] = _bin_yhh_child(merged["TRYHHCHILD"])
    out["x_income_bracket_code"] = clean_id(merged["HEFAMINC"])
    out["x_tenure_code"] = clean_id(merged["HETENURE"])
    out["x_diary_day_code"] = clean_id(merged["TUDIARYDAY"])
    out["x_holiday_code"] = clean_id(merged["TRHOLIDAY"])
    out["aux_age_years"] = pd.to_numeric(merged["TEAGE"], errors="coerce").values
    out["aux_hh_size_int"] = pd.to_numeric(merged[hsz_col], errors="coerce").values
    out["aux_dt_ind_code"] = clean_id(merged["TRDTIND1"]) if "TRDTIND1" in merged.columns else "__NA__"
    out["aux_dt_occ_code"] = clean_id(merged["TRDTOCC1"]) if "TRDTOCC1" in merged.columns else "__NA__"
    out["aux_major_occ_code"] = clean_id(merged["TRMJOCC1"]) if "TRMJOCC1" in merged.columns else "__NA__"

    out["w_raw"] = w_raw
    out["w_norm"] = w_raw / w_raw.sum()
    out["t50_unclassified_min"] = merged["t50_unclassified_min"].values

    for col in Y_COLS:
        out[col] = merged[col].values

    # Native 23-attribute BLS ATUS 2024 space (exclude duplicate x_race_6cat & x_division_code to avoid exact colinear dups)
    x_cols = [c for c in out.columns if c.startswith("x_") and c not in {"x_race_6cat", "x_division_code"}]
    out_dir.mkdir(parents=True, exist_ok=True)
    rep_meta = _save_repwgts_npz(
        atus_dir / "atuswgts_2024.dat",
        out["person_id"],
        out_dir / "us_atus2024_repwgts.npz",
        prefix="FINLWGT",
    )
    meta = validate_harmonized_output(
        out,
        "US_ATUS_2024",
        x_cols,
        extra_meta={
            "weight_column": w_col,
            "t50_weighted_mean_min": round(float(np.sum(out["t50_unclassified_min"].values * out["w_norm"].values)), 2),
            "replicate_weights": rep_meta,
            "replicate_variance_formula": "4/160 * sum_{r=1..160} (Y_r - Y_0)^2 (ATUS User Guide Ch. 7.5)",
        },
    )

    save_table(out, out_dir / "us_atus2024_harmonized")
    with open(out_dir / "us_atus2024_meta.json", "w") as f:
        json.dump(meta, f, indent=2)
    return out, meta


def process_us_atus_pooled_0325(atus_dir: Path, out_dir: Path) -> Tuple[pd.DataFrame, Dict]:
    """
    Process BLS pooled ATUS 2003-2025 microdata (n = 258,954):
      - Uses TUFNWGTP (2006 weighting method) for 2003-2019 and 2021-2025.
      - Uses TU20FWGT for 2020 (n=8,782), which omits March 18 - May 9 pandemic
        suspension and lacks replicate weights in atuswgts_0325.dat.
      - Harmonizes GEMETSTA (2003-2004) + GTMETSTA (2004-2025) and PTDTRACE
        across the 2012 race-code expansion into continuous 16-attribute X_trend,
        keeping HEFAMINC separate for post-2010 robustness checks.
    """
    summ = read_atus_table(atus_dir / "atussum_0325.dat")
    summ["TUCASEID"] = clean_id(summ["TUCASEID"])
    y_df, t50_min = _compute_atus_icatus_y(summ)
    y_df["t50_unclassified_min"] = t50_min

    cps_cols = ["TUCASEID", "TULINENO", "GEREG", "PEMARITL", "HRNUMHOU", "HETENURE", "HEFAMINC", "HUFAMINC"]
    cps = pd.read_csv(atus_dir / "atuscps_0325.dat", usecols=cps_cols, low_memory=False)
    cps["TUCASEID"] = clean_id(cps["TUCASEID"])
    cps_r = cps[cps["TULINENO"] == 1].drop_duplicates("TUCASEID").copy()

    merged = summ.merge(cps_r.drop(columns=["TULINENO"]), on="TUCASEID", how="inner").merge(y_df, on="TUCASEID", how="inner")
    assert len(merged) > 0, "Pooled ATUS 0325 merge produced 0 rows!"

    yr = pd.to_numeric(merged["TUYEAR"], errors="coerce").astype(int)
    w_main = pd.to_numeric(merged["TUFNWGTP"], errors="coerce")
    w_2020 = pd.to_numeric(merged["TU20FWGT"], errors="coerce")
    w_use = np.where(yr == 2020, w_2020, w_main)
    valid_w = np.isfinite(w_use) & (w_use > 0)
    merged = merged[valid_w].copy().reset_index(drop=True)
    yr = yr[valid_w].values
    w_use = w_use[valid_w]

    gt = pd.to_numeric(merged["GTMETSTA"], errors="coerce")
    ge = pd.to_numeric(merged["GEMETSTA"], errors="coerce")
    metro_merged = np.where(gt >= 1, gt.astype(int).astype(str), np.where(ge >= 1, ge.astype(int).astype(str), "__NA__"))

    out = pd.DataFrame(index=merged.index)
    out["person_id"] = merged["TUCASEID"]
    out["year"] = yr
    out["is_2020_pandemic"] = (yr == 2020)

    out["x_age_band"] = pd.cut(
        pd.to_numeric(merged["TEAGE"], errors="coerce"),
        bins=[14, 17, 25, 44, 64, 150],
        labels=["15-17", "18-25", "26-44", "45-64", "65+"],
    ).astype(str)
    out["x_sex_code"] = clean_id(merged["TESEX"])
    out["x_race_6cat"] = _harmonize_ptdtrace_6cat(merged["PTDTRACE"])
    out["x_hispanic_code"] = clean_id(merged["PEHSPNON"])
    out["x_region_code"] = clean_id(merged["GEREG"])
    out["x_metro_code"] = pd.Series(metro_merged, index=merged.index).astype(str)
    out["x_marital_code"] = clean_id(merged["PEMARITL"])
    out["x_education_code"] = clean_id(merged["PEEDUCA"])
    out["x_employment_code"] = clean_id(merged["TELFS"])
    out["x_ft_pt_code"] = clean_id(merged["TRDPFTPT"])
    out["x_multi_job_code"] = clean_id(merged["TEMJOT"])
    out["x_spouse_present_code"] = clean_id(merged["TRSPPRES"])
    out["x_hh_size_band"] = pd.cut(
        pd.to_numeric(merged["HRNUMHOU"], errors="coerce"),
        bins=[0, 1, 2, 4, 6, 100],
        labels=["1", "2", "3-4", "5-6", "7+"],
    ).astype(str)
    out["x_nchild_band"] = _bin_nchild(merged["TRCHILDNUM"])
    out["x_diary_day_code"] = clean_id(merged["TUDIARYDAY"])
    out["x_holiday_code"] = clean_id(merged["TRHOLIDAY"])
    # Optional covariates with 2010+ break / supplementary metadata
    out["aux_tenure_code"] = clean_id(merged["HETENURE"])
    out["aux_hefaminc_2010p"] = clean_id(merged["HEFAMINC"])

    out["w_raw"] = w_use
    out["w_norm"] = w_use / w_use.sum()
    out["t50_unclassified_min"] = merged["t50_unclassified_min"].values
    for col in Y_COLS:
        out[col] = merged[col].values

    x_cols = [c for c in out.columns if c.startswith("x_")]
    out_dir.mkdir(parents=True, exist_ok=True)
    rep_meta = _save_repwgts_npz(
        atus_dir / "atuswgts_0325.dat",
        out["person_id"],
        out_dir / "us_atus0325_repwgts.npz",
        prefix="TUFNWGTP",
    )
    meta = validate_harmonized_output(
        out,
        "US_ATUS_2003_2025",
        x_cols,
        extra_meta={
            "years": [int(y) for y in sorted(np.unique(yr))],
            "n_2020_pandemic": int((yr == 2020).sum()),
            "weight_rule": "TUFNWGTP (2003-2019, 2021-2025); TU20FWGT (2020 partial year, no replicate weights)",
            "replicate_weights": rep_meta,
        },
    )
    save_table(out, out_dir / "us_atus0325_harmonized")
    with open(out_dir / "us_atus0325_meta.json", "w") as f:
        json.dump(meta, f, indent=2)
    return out, meta


# ==============================================================================
# 8. IPUMS MTUS v1.5 FIXED-WIDTH INGESTION (DDI-DRIVEN)
# ==============================================================================
MTUS_ACT_COLS: List[str] = [
    "ACT_WORK", "ACT_UNDOM", "ACT_CHCARE", "ACT_CIVIC", "ACT_EDUCA",
    "ACT_PCARE", "ACT_PHYSICAL", "ACT_INHOME", "ACT_OUTHOME", "ACT_MEDIA",
    "ACT_TRAVEL", "ACT_NOREC",
]


def parse_mtus_ddi_layout(xml_path: Path) -> Tuple[List[Tuple[int, int]], List[str]]:
    """Parse exact 1-indexed fixed-width byte positions from IPUMS DDI 2.5 XML."""
    ns = {"d": "ddi:codebook:2_5"}
    root = ET.parse(xml_path).getroot()
    colspecs: List[Tuple[int, int]] = []
    colnames: List[str] = []
    for var in root.findall(".//d:dataDscr/d:var", ns):
        loc = var.find("d:location", ns)
        colspecs.append((int(loc.attrib["StartPos"]) - 1, int(loc.attrib["EndPos"])))
        colnames.append(var.attrib["name"])
    assert len(colnames) == 38, f"Expected 38 MTUS DDI variables, got {len(colnames)}"
    return colspecs, colnames


def process_mtus_v1_5(mtus_dir: Path, out_dir: Path) -> Tuple[pd.DataFrame, Dict]:
    """
    Parse hierarchical fixed-width mtus_00001.dat using mtus_00001.xml DDI byte layout.
    Retains good-diary records (PROPWT > 0 per DDI BADCASE rule), records dropped counts
    per country, and preserves both 12 MTUS activity minutes and 5 shared macro domains.
    """
    xml_path = mtus_dir / "mtus_00001.xml"
    dat_path = mtus_dir / "mtus_00001.dat"
    colspecs, colnames = parse_mtus_ddi_layout(xml_path)
    raw = pd.read_fwf(dat_path, colspecs=colspecs, names=colnames, dtype=str, keep_default_na=False)
    raw = raw[raw["RECTYPE"] == "2"].copy()
    raw["PROPWT_num"] = pd.to_numeric(raw["PROPWT"], errors="coerce")

    sample_audit = {}
    for samp, g in raw.groupby("SAMPLE"):
        good_m = g["PROPWT_num"] > 0
        sample_audit[samp] = {
            "n_total": int(len(g)),
            "n_good_propwt": int(good_m.sum()),
            "n_dropped_zero_propwt": int((~good_m).sum()),
        }

    df = raw[raw["PROPWT_num"] > 0].copy().reset_index(drop=True)
    for c in MTUS_ACT_COLS + ["AGE", "HHLDSIZE", "NCHILD"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    act_sum = df[MTUS_ACT_COLS].sum(axis=1)
    max_dev = float((act_sum - 1440.0).abs().max())
    assert max_dev < 1.5, f"MTUS activity budget deviation {max_dev}"

    out = pd.DataFrame(index=df.index)
    out["sample"] = df["SAMPLE"].astype(str)
    out["country"] = df["COUNTRY"].astype(str)
    out["year"] = pd.to_numeric(df["YEAR"], errors="coerce").astype(int)
    out["person_id"] = df["SAMPLE"] + "_" + df["IDENT"]
    # Household cluster ID where meaningful (note CA2010 has constant HLDID=0, 1 respondent/HH)
    has_hh = (pd.to_numeric(df["HLDID"], errors="coerce") > 0)
    out["cluster_id"] = np.where(has_hh, df["SAMPLE"] + "_" + df["HLDID"], out["person_id"])

    out["x_age_band"] = pd.cut(
        df["AGE"],
        bins=[5, 17, 25, 44, 64, 150],
        labels=["10-17", "18-25", "26-44", "45-64", "65+"],
    ).astype(str)
    out["x_sex_code"] = clean_id(df["SEX"])
    out["x_hhtype_code"] = clean_id(df["HHTYPE"])
    out["x_hh_size_band"] = pd.cut(
        df["HHLDSIZE"],
        bins=[0, 1, 2, 4, 6, 100],
        labels=["1", "2", "3-4", "5-6", "7+"],
    ).astype(str)
    out["x_nchild_band"] = _bin_nchild(df["NCHILD"])
    out["x_famstat_code"] = clean_id(df["FAMSTAT"])
    out["x_agekid_code"] = clean_id(df["AGEKID"])
    out["x_civstat_code"] = clean_id(df["CIVSTAT"])
    out["x_cohab_code"] = clean_id(df["COHAB"])
    out["x_edtry_code"] = clean_id(df["EDTRY"])
    out["x_emp_code"] = clean_id(df["EMP"])
    out["x_unemp_code"] = clean_id(df["UNEMP"])
    # Retain RETIRED and INCOME as explicit columns (with known -9 structural absence in ZA10 / AR21)
    out["x_retired_code"] = clean_id(df["RETIRED"])
    out["x_income_code"] = clean_id(df["INCOME"])

    out["w_raw"] = df["PROPWT_num"].values
    # Country-normalized weight (each country sums to 1.0) and pooled equal-country weight
    out["w_country_norm"] = out.groupby("sample")["w_raw"].transform(lambda s: s / s.sum())
    out["w_norm"] = out["w_raw"] / out["w_raw"].sum()

    for c in MTUS_ACT_COLS:
        out[c.lower()] = df[c].values

    # 5 cross-country harmonized macro domains for comparison with India TUS & ATUS
    out["m1_work_prod"] = df["ACT_WORK"].values
    out["m2_domestic_care"] = (df["ACT_UNDOM"] + df["ACT_CHCARE"]).values
    out["m3_education"] = df["ACT_EDUCA"].values
    out["m4_civic_leisure_travel"] = (
        df["ACT_CIVIC"] + df["ACT_INHOME"] + df["ACT_OUTHOME"] + df["ACT_MEDIA"]
        + df["ACT_PHYSICAL"] + df["ACT_TRAVEL"] + df["ACT_NOREC"]
    ).values
    out["m5_personal_care"] = df["ACT_PCARE"].values

    x_cols_12 = [c for c in out.columns if c.startswith("x_") and c not in {"x_retired_code", "x_income_code"}]
    out_dir.mkdir(parents=True, exist_ok=True)
    save_table(out, out_dir / "mtus_v1_5_harmonized")
    meta = {
        "dataset": "IPUMS_MTUS_v1.5",
        "n_respondents_good_propwt": int(len(out)),
        "sample_audit": sample_audit,
        "x_common_12_columns": x_cols_12,
        "x_all_14_columns": x_cols_12 + ["x_retired_code", "x_income_code"],
        "max_time_budget_dev_min": round(max_dev, 4),
        "weighted_mean_minutes_by_sample": {
            samp: {c.lower(): round(float(np.sum(g[c.lower()].values * g["w_country_norm"].values)), 2) for c in MTUS_ACT_COLS}
            for samp, g in out.groupby("sample")
        },
    }
    with open(out_dir / "mtus_v1_5_meta.json", "w") as f:
        json.dump(meta, f, indent=2)
    return out, meta


# ==============================================================================
# 9. CLI ENTRY POINT
# ==============================================================================
def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 1 Microdata Harmonization Pipeline")
    parser.add_argument("--india", action="store_true", help="Process India TUS 2024")
    parser.add_argument("--hh", type=Path, help="Path to tus106HH.csv or TUS106HH.TXT")
    parser.add_argument("--per", type=Path, help="Path to tus106PER.csv or TUS106PER.TXT")
    parser.add_argument("--slot-mode", default="major_only", choices=["major_only", "equal_split"])
    parser.add_argument(
        "--weight-mode",
        default="mult_div_100",
        choices=list(INDIA_TUS_WEIGHT_MODES.keys()),
        help="Default 'mult_div_100' per README_TUS_2024.docx pooled all-sub-rounds rule",
    )
    parser.add_argument(
        "--major-flag-value",
        default=VERIFIED_MAJOR_ACTIVITY_CODE,
        help="Major_Activity_Flag code ('1'=major, '2'=minor per Instructions_TUS_2024.pdf Sec 3.6.14)",
    )
    parser.add_argument(
        "--chunksize",
        type=int,
        default=200_000,
        help="Chunk size (rows) for streaming CSV tus106PER.csv ingestion (default: 200000)",
    )
    parser.add_argument("--atus", action="store_true", help="Process US ATUS 2024")
    parser.add_argument("--atus-dir", type=Path, default=Path("data/raw/atus_2024"), help="Directory with atus*_2024.dat files")
    parser.add_argument("--atus-pooled", action="store_true", help="Process US ATUS 2003-2025 pooled files")
    parser.add_argument("--atus-0325-dir", type=Path, default=Path("data/raw/atus_2003_2025"), help="Directory with atus*_0325.dat files")
    parser.add_argument("--mtus", action="store_true", help="Process IPUMS MTUS v1.5 fixed-width extract")
    parser.add_argument("--mtus-dir", type=Path, default=Path("data/raw/mtus_v1_5"), help="Directory with mtus_00001.dat and mtus_00001.xml")
    parser.add_argument("--out", type=Path, default=Path("data/processed"))
    args = parser.parse_args()

    if not any([args.india, args.atus, args.atus_pooled, args.mtus]):
        parser.print_help()
        return

    if args.india:
        assert args.hh and args.per, "Provide --hh and --per paths for India TUS 2024"
        prefix = "india_tus2024" if args.slot_mode == "major_only" else f"india_tus2024_{args.slot_mode}"
        _, meta = process_india_tus2024(
            args.hh,
            args.per,
            args.out,
            slot_allocation=args.slot_mode,
            weight_mode=args.weight_mode,
            major_flag_value=args.major_flag_value,
            chunksize=args.chunksize,
            out_prefix=prefix,
        )
        print(json.dumps(meta, indent=2))

    if args.atus:
        _, meta = process_us_atus2024(args.atus_dir, args.out)
        print(json.dumps(meta, indent=2))

    if args.atus_pooled:
        _, meta = process_us_atus_pooled_0325(args.atus_0325_dir, args.out)
        print(json.dumps(meta, indent=2))

    if args.mtus:
        _, meta = process_mtus_v1_5(args.mtus_dir, args.out)
        print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
