import pandas as pd


PROFILE_FEATURES = [
    "Gender",
    "ParentalEducation",
    "StudyTimeWeekly",
    "Absences",
    "Tutoring",
    "ParentalSupport",
]
FEATURE_COLUMNS = ["CATScore", *PROFILE_FEATURES]
OUTCOME_MAP = {
    "FAIL": 0,
    "FAILED": 0,
    "F": 0,
    "PASS": 1,
    "PASSED": 1,
    "P": 1,
}
LOOKUP_COLUMNS = [
    "StudentID",
    "StudentName",
    "Program",
    "YearOfStudy",
    "CourseCode",
    "CourseName",
    "AcademicYear",
    "SemesterID",
    "RegistrationDate",
    "CATScore",
]


def load_pass_fail_records(data_path):
    df = pd.read_csv(data_path)
    required_columns = {
        "StudentID",
        "Outcome",
        "CourseCode",
        "CourseName",
        "SemesterID",
        "RegistrationDate",
        *FEATURE_COLUMNS,
    }
    missing_columns = required_columns.difference(df.columns)
    if missing_columns:
        raise ValueError(
            "Integrated dataset is missing required columns: "
            + ", ".join(sorted(missing_columns))
        )

    outcome_labels = (
        df["Outcome"].astype("string").str.strip().str.upper().map(OUTCOME_MAP)
    )
    cat_scores = pd.to_numeric(df["CATScore"], errors="coerce")
    labeled_mask = outcome_labels.notna() & cat_scores.notna()
    profile_mask = df[PROFILE_FEATURES].notna().all(axis=1)

    profiles = df.loc[
        profile_mask,
        ["StudentID", *PROFILE_FEATURES],
    ].copy()
    if profiles["StudentID"].isna().any():
        raise ValueError("A student feature profile has no StudentID.")
    if profiles["StudentID"].duplicated().any():
        raise ValueError("Student feature profiles contain duplicate StudentIDs.")
    if profiles.empty:
        raise ValueError("No complete student feature profiles were found.")

    lookup_columns = [column for column in LOOKUP_COLUMNS if column in df.columns]
    labeled_rows = df.loc[labeled_mask, lookup_columns].copy()
    labeled_rows["CATScore"] = cat_scores.loc[labeled_mask]
    labeled_rows["PassTarget"] = outcome_labels.loc[labeled_mask].astype(int)

    records = labeled_rows.merge(
        profiles,
        on="StudentID",
        how="left",
        validate="many_to_one",
        indicator=True,
    )
    unmatched = int((records["_merge"] != "both").sum())
    if unmatched:
        raise ValueError(
            f"{unmatched} pass/fail records could not be matched to student profiles by StudentID."
        )
    return records.drop(columns="_merge")
