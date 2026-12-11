import html
import pickle
import re
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit
import webbrowser

import numpy as np
import pandas as pd

from pass_fail_data import FEATURE_COLUMNS, load_pass_fail_records


BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "docs" / "integrated_dataset.csv"
MODEL_PATH = BASE_DIR / "pass_fail_model.pkl"
HOST = "127.0.0.1"
PORT = 8000

DISPLAY_FIELDS = [
    "StudentID",
    "Program",
    "YearOfStudy",
    "CourseCode",
    "CourseName",
    "AcademicYear",
    "CATScore",
    "Gender",
    "ParentalEducation",
    "StudyTimeWeekly",
    "Absences",
    "Tutoring",
    "ParentalSupport",
]
FEATURE_LABELS = {
    "CATScore": "CAT score",
    "Gender": "Gender",
    "ParentalEducation": "Parental education",
    "StudyTimeWeekly": "Study time per week",
    "Absences": "Absences",
    "Tutoring": "Tutoring",
    "ParentalSupport": "Parental support",
}
QUERY_STOP_WORDS = {
    "a", "about", "and", "can", "could", "details", "do", "does", "fail",
    "failed", "for", "give", "how", "in", "information", "is", "many",
    "me", "of", "or", "pass", "passed", "please", "predict", "should",
    "show", "student", "students", "tell", "the", "this", "to", "what",
    "who", "would",
}

PAGE_STYLE = """
<style>
    body { font-family: system-ui, sans-serif; background: #f3f6fb; color: #172033; margin: 0; }
    main { max-width: 860px; margin: 48px auto; padding: 0 20px; }
    .panel, .student { background: white; border: 1px solid #dce3ee; border-radius: 12px; padding: 24px; margin: 16px 0; }
    h1 { margin-bottom: 8px; }
    .muted { color: #5e6b80; }
    form { display: flex; gap: 10px; margin-top: 20px; }
    input { flex: 1; min-width: 0; border: 1px solid #b8c4d6; border-radius: 8px; padding: 12px; font-size: 16px; }
    button { border: 0; border-radius: 8px; padding: 12px 20px; color: white; background: #2459c4; font-size: 16px; cursor: pointer; }
    dl { display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 12px; }
    dt { color: #5e6b80; font-size: 13px; }
    dd { margin: 3px 0 0; font-weight: 600; }
    .prediction { border-left: 4px solid #2459c4; padding: 10px 14px; background: #f2f6ff; }
    .error { color: #9c2525; }
    @media (max-width: 520px) { form { flex-direction: column; } main { margin-top: 24px; } }
</style>
"""

PAGE_HEADER = """
<!doctype html>
<html lang="en">
<head>
    <meta charset="utf-8">
    <meta name="viewport" content="width=device-width, initial-scale=1">
    <title>Pass/fail prediction</title>
    {style}
</head>
<body>
<main>
    <section class="panel">
        <h1>Pass/fail prediction</h1>
        <p class="muted">Ask about a student by name or ID, or ask how many students may pass or fail a course.</p>
        <form action="/" method="get">
            <input name="q" value="{query}" placeholder="Ask a student or course question" aria-label="Ask a student or course question" required>
            <button type="submit">Search</button>
        </form>
        <p class="muted">Examples: “Can Boniface Ndolo pass BIT101?” or “How many students may fail Database Systems?”</p>
    </section>
    {results}
</main>
</body>
</html>
"""


def display_value(value):
    if pd.isna(value):
        return "Not available"
    if isinstance(value, (float, np.floating)) and value.is_integer():
        return str(int(value))
    return str(value)


def predict_student(row, model_data):
    prediction = prediction_details(row, model_data)
    return prediction[0] if prediction else None


def prediction_details(row, model_data):
    values = np.array(
        [pd.to_numeric(row.get(feature), errors="coerce") for feature in FEATURE_COLUMNS],
        dtype=float,
    )
    if not np.isfinite(values).all():
        return None

    scaled_values = (values - model_data["means"]) / model_data["stds"]
    logit = np.clip(scaled_values @ model_data["coefficients"] + model_data["bias"], -35, 35)
    pass_probability = float(1 / (1 + np.exp(-logit)))
    contributions = scaled_values * model_data["coefficients"]
    top_factors = sorted(
        zip(FEATURE_COLUMNS, values, contributions),
        key=lambda item: abs(item[2]),
        reverse=True,
    )[:3]
    return pass_probability, top_factors


def normalize_search_text(value):
    return re.sub(r"[^a-z0-9]+", " ", str(value).casefold()).strip()


def latest_student_course_rows(df):
    latest = df.copy()
    latest["_semester_order"] = pd.to_numeric(latest["SemesterID"], errors="coerce")
    latest["_registration_order"] = pd.to_datetime(
        latest["RegistrationDate"],
        format="mixed",
        dayfirst=True,
        errors="coerce",
    )
    latest = latest.sort_values(
        ["StudentID", "CourseCode", "_semester_order", "_registration_order"],
        kind="stable",
        na_position="first",
    )
    return latest.drop_duplicates(["StudentID", "CourseCode"], keep="last").drop(
        columns=["_semester_order", "_registration_order"]
    )


def course_catalog(df):
    courses = []
    codes = df["CourseCode"].dropna().astype(str).str.strip().unique()
    for code in codes:
        rows = df.loc[df["CourseCode"].astype(str).str.strip() == code]
        names = rows["CourseName"].dropna().astype(str).str.strip()
        courses.append((code, names.iloc[0] if not names.empty else code))
    return courses


def find_course(query, df):
    query_text = f" {normalize_search_text(query)} "
    courses = sorted(course_catalog(df), key=lambda item: len(item[0]) + len(item[1]), reverse=True)
    for code, name in courses:
        search_terms = (normalize_search_text(code), normalize_search_text(name))
        if any(term and f" {term} " in query_text for term in search_terms):
            return code, name
    return None


def find_student_records(query, df):
    id_match = re.search(r"(?<![A-Za-z0-9])(\d+)(?![A-Za-z0-9])", query)
    if id_match:
        student_id = int(id_match.group(1))
        numeric_ids = pd.to_numeric(df["StudentID"], errors="coerce")
        return df.loc[numeric_ids == student_id]

    normalized_query = f" {normalize_search_text(query)} "
    student_names = (
        df["StudentName"].dropna().astype(str).str.strip().drop_duplicates().tolist()
    )
    normalized_names = [
        (name, normalize_search_text(name))
        for name in student_names
        if normalize_search_text(name)
    ]
    full_name_matches = [
        (name, normalized_name)
        for name, normalized_name in normalized_names
        if f" {normalized_name} " in normalized_query
    ]
    if full_name_matches:
        _, selected_name = max(full_name_matches, key=lambda item: len(item[1]))
        row_names = df["StudentName"].fillna("").astype(str).map(normalize_search_text)
        return df.loc[row_names == selected_name]

    cleaned_query = normalize_search_text(query)
    for code, name in course_catalog(df):
        for term in (normalize_search_text(code), normalize_search_text(name)):
            if term:
                cleaned_query = f" {cleaned_query} ".replace(f" {term} ", " ").strip()
    tokens = [
        token
        for token in cleaned_query.split()
        if token not in QUERY_STOP_WORDS and not token.isdecimal()
    ]
    partial_name = " ".join(tokens)
    if not partial_name:
        return df.iloc[0:0]
    row_names = df["StudentName"].fillna("").astype(str).map(normalize_search_text)
    return df.loc[row_names.str.contains(partial_name, regex=False)]


def is_count_question(query):
    normalized_query = normalize_search_text(query)
    return any(
        phrase in normalized_query
        for phrase in ("how many", "number of", "count", "total students")
    )


def render_course_counts(course, df, model_data):
    code, name = course
    course_rows = latest_student_course_rows(df)
    course_rows = course_rows.loc[
        course_rows["CourseCode"].astype(str).str.strip().str.casefold()
        == code.strip().casefold()
    ]
    probabilities = course_rows.apply(
        lambda row: predict_student(row, model_data),
        axis=1,
    )
    has_prediction = probabilities.notna()
    predicted_pass = probabilities.loc[has_prediction] >= model_data["pass_threshold"]
    pass_count = int(predicted_pass.sum())
    fail_count = int((~predicted_pass).sum())
    unavailable_count = int((~has_prediction).sum())
    total = int(len(course_rows))
    return (
        '<section class="student">'
        f"<h2>{html.escape(code)} — {html.escape(name)}</h2>"
        f"<p>Distinct students with a prediction: <strong>{pass_count + fail_count}</strong></p>"
        f"<p>Predicted to pass: <strong>{pass_count}</strong></p>"
        f"<p>Predicted to fail: <strong>{fail_count}</strong></p>"
        f"<p>No prediction available: <strong>{unavailable_count}</strong></p>"
        "<p class=\"muted\">Each student is counted once, using their latest recorded "
        "semester for this course.</p>"
        f"<p class=\"muted\">Total course records checked: {total}</p>"
        "</section>"
    )


def render_student_record(row, model_data):
    name = display_value(row.get("StudentName"))
    if name == "Not available":
        name = f"Student {display_value(row.get('StudentID'))}"

    fields = []
    for field in DISPLAY_FIELDS:
        if field in row.index:
            value = row[field]
            if field == "Gender" and pd.notna(value):
                gender = pd.to_numeric(value, errors="coerce")
                if gender in (0, 1):
                    value = "Female" if gender == 0 else "Male"
            fields.append(
                f"<div><dt>{html.escape(field)}</dt>"
                f"<dd>{html.escape(display_value(value))}</dd></div>"
            )

    details = prediction_details(row, model_data)
    if details is None:
        prediction_html = (
            '<p class="muted">No prediction available because one or more model inputs are missing.</p>'
        )
    else:
        pass_probability, factors = details
        predicted_class = "Pass" if pass_probability >= model_data["pass_threshold"] else "Fail"
        answer = "Yes" if predicted_class == "Pass" else "No"
        factor_items = []
        for feature, value, contribution in factors:
            if feature == "Gender" and value in (0, 1):
                shown_value = "Female" if value == 0 else "Male"
            else:
                shown_value = display_value(value)
            if contribution > 0:
                direction = "toward Pass"
            elif contribution < 0:
                direction = "toward Fail"
            else:
                direction = "neutral"
            factor_items.append(
                f"<li>{html.escape(FEATURE_LABELS[feature])} "
                f"({html.escape(shown_value)}) contributes {direction}</li>"
            )
        prediction_html = (
            f'<p class="prediction"><strong>Answer: {answer} — predicted {predicted_class}</strong>'
            f" &mdash; estimated pass probability: {pass_probability:.1%}.</p>"
            '<p><strong>Factors most affecting this estimate:</strong></p>'
            f"<ul>{''.join(factor_items)}</ul>"
        )

    return (
        '<article class="student">'
        f"<h2>{html.escape(name)}</h2>"
        f"<dl>{''.join(fields)}</dl>"
        f"{prediction_html}"
        "</article>"
    )


def render_results(query, df, model_data):
    if not query:
        return '<p class="muted">Ask about a student or course. Example: “Can student 1001 pass BIT101?”</p>'

    course = find_course(query, df)
    students = find_student_records(query, df)
    if is_count_question(query) or (course is not None and students.empty):
        if course is None:
            available_courses = ", ".join(
                f"{code} ({name})" for code, name in course_catalog(df)
            )
            return (
                '<section class="student error">Include a course code or name. '
                f"Available courses: {html.escape(available_courses)}.</section>"
            )
        return render_course_counts(course, df, model_data)

    if students.empty:
        return (
            f'<section class="student error">No student found for “{html.escape(query)}”. '
            "Try a student name or ID, or ask for a course count.</section>"
        )

    matches = latest_student_course_rows(students)
    if course is not None:
        matches = matches.loc[
            matches["CourseCode"].astype(str).str.strip().str.casefold()
            == course[0].strip().casefold()
        ]
    if matches.empty:
        return (
            f'<section class="student error">No matching course record found for '
            f"“{html.escape(query)}”.</section>"
        )

    output = [f'<p class="muted">Found {len(matches)} student-course record(s).</p>']
    output.extend(render_student_record(row, model_data) for _, row in matches.head(50).iterrows())
    if len(matches) > 50:
        output.append('<p class="muted">Showing the first 50 matches.</p>')
    return "\n".join(output)


def create_handler(df, model_data):
    class StudentLookupHandler(BaseHTTPRequestHandler):
        def do_GET(self):
            request = urlsplit(self.path)
            if request.path != "/":
                self.send_error(404)
                return

            query = parse_qs(request.query).get("q", [""])[0].strip()
            results = render_results(query, df, model_data)
            page = PAGE_HEADER.format(
                style=PAGE_STYLE,
                query=html.escape(query, quote=True),
                results=results,
            )
            response = page.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(response)))
            self.end_headers()
            self.wfile.write(response)

        def log_message(self, format_string, *args):
            print(f"{self.address_string()} - {format_string % args}")

    return StudentLookupHandler


def main():
    if not DATA_PATH.is_file():
        raise FileNotFoundError(f"Integrated dataset not found: {DATA_PATH}")
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(
            f"Trained model not found: {MODEL_PATH}. Run `python train.py` first."
        )

    with MODEL_PATH.open("rb") as model_file:
        model_data = pickle.load(model_file)
    df = load_pass_fail_records(DATA_PATH)

    server = ThreadingHTTPServer(
        (HOST, PORT),
        create_handler(df, model_data),
    )
    url = f"http://{HOST}:{PORT}"
    print(f"Student lookup is available at {url} (press Ctrl+C to stop).")
    webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping student lookup.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
