
# prompts - shared by LlamaModel and the training data

import json


def build_plan_prompt(question):
    return f"""
You are the planning model for an F1 statistics agent.

Choose the tool or tools needed to answer the user's question.

Available tools:

1. get_race_results
   Arguments: year (integer), race (string)
   Use for race results, finishing positions, and race winners.

2. get_qualifying_results
   Arguments: year (integer), race (string)
   Use for qualifying results and pole position.

3. get_fastest_lap
   Arguments: year (integer), race (string)
   Use for the fastest lap during a race.

4. get_driver_standings
   Arguments: year (integer)
   Use for the championship standings for a season.

Return only a JSON object with this format:

{{
  "tool_calls": [
    {{
      "tool": "get_race_results",
      "arguments": {{
        "year": 2025,
        "race": "Miami"
      }}
    }}
  ]
}}

For questions requiring multiple tools, include multiple
items in tool_calls.

Do not answer the F1 question yourself.
Only create the tool plan.

User question: {question}
"""


def _driver_summary(row):
    """Keep only the important driver information."""
    if not isinstance(row, dict):
        return row

    fields = [
        "driver",
        "driver_number",
        "team",
        "position",
        "points",
        "dnf",
        "dns",
        "disqualified"
    ]

    return {
        field: row[field]
        for field in fields
        if field in row
    }


def _summarize_tool_results(tool_results, question):
    """Create concise summaries of the returned tool data."""

    summaries = []
    pole_sitter = None
    race_rows = None

    question_lower = question.lower()

    for result in tool_results:

        tool_name = result.get("tool")
        data = result.get("data") or {}

        if not result.get("ok"):
            summaries.append({
                "tool": tool_name,
                "success": False,
                "error": result.get("error")
            })
            continue

        if tool_name == "get_qualifying_results":

            rows = data.get("results", [])

            pole_sitter = next(
                (
                    row for row in rows
                    if row.get("position") == 1
                ),
                None
            )

            summaries.append({
                "tool": tool_name,
                "year": data.get("year"),
                "race": data.get("race"),
                "pole_sitter": _driver_summary(pole_sitter),
                "top_3": [
                    _driver_summary(row)
                    for row in rows
                    if row.get("position") is not None
                ][:3]
            })

        elif tool_name == "get_race_results":

            rows = data.get("results", [])
            race_rows = rows

            top_3 = [
                row for row in rows
                if row.get("position") is not None
            ][:3]

            # Also include a driver explicitly mentioned in the question.
            mentioned = [
                row for row in rows
                if row.get("driver")
                and str(row["driver"]).lower() in question_lower
            ]

            selected = []
            seen = set()

            for row in top_3 + mentioned:
                driver_id = row.get("driver_number") or row.get("driver")

                if driver_id not in seen:
                    selected.append(_driver_summary(row))
                    seen.add(driver_id)

            summaries.append({
                "tool": tool_name,
                "year": data.get("year"),
                "race": data.get("race"),
                "winner": next(
                    (
                        _driver_summary(row)
                        for row in rows
                        if row.get("position") == 1
                    ),
                    None
                ),
                "relevant_results": selected
            })

        elif tool_name == "get_fastest_lap":

            summaries.append({
                "tool": tool_name,
                "data": data
            })

        elif tool_name == "get_driver_standings":

            rows = data.get("standings", [])

            top_10 = rows[:10]

            mentioned = [
                row for row in rows
                if row.get("driver")
                and str(row["driver"]).lower() in question_lower
            ]

            selected = []
            seen = set()

            for row in top_10 + mentioned:
                driver_id = row.get("driver_number") or row.get("driver")

                if driver_id not in seen:
                    selected.append(_driver_summary(row))
                    seen.add(driver_id)

            summaries.append({
                "tool": tool_name,
                "year": data.get("year"),
                "latest_race_session": data.get("latest_race_session"),
                "relevant_standings": selected
            })

        else:
            summaries.append({
                "tool": tool_name,
                "data": data
            })

    # Compare the pole sitter with the race results when both are available.
    comparison = None

    if pole_sitter and race_rows is not None:

        pole_number = pole_sitter.get("driver_number")

        same_driver = next(
            (
                row for row in race_rows
                if row.get("driver_number") == pole_number
            ),
            None
        )

        if same_driver:
            finishing_position = same_driver.get("position")

            comparison = {
                "pole_sitter": pole_sitter.get("driver"),
                "driver_number": pole_number,
                "qualifying_position": 1,
                "race_finishing_position": finishing_position,
                "pole_sitter_won_race": (
                    finishing_position == 1
                    if finishing_position is not None
                    else None
                )
            }

    return summaries, comparison


def build_answer_prompt(question, tool_results):

    summaries, comparison = _summarize_tool_results(
        tool_results,
        question
    )

    evidence = {
        "tool_summaries": summaries,
        "cross_tool_comparison": comparison
    }

    return f"""
You are an assistant answering Formula 1 statistics questions.

Answer the user's original question using the summarized tool data.

Original user question:
{question}

Relevant tool evidence:
{json.dumps(evidence, indent=2, ensure_ascii=False, default=str)}

Instructions:
- Answer the original question directly.
- Use the summarized tool data as your factual evidence.
- Match drivers using their driver numbers when comparing sessions.
- Pay close attention to the position values.
- Position 1 means first place and position 2 means second place.
- If cross_tool_comparison is provided, use it when answering
  questions about whether the pole sitter won.
- Do not contradict the cross-tool comparison.
- Do not confuse one driver's finishing position with another driver's.
- Do not invent statistics.
- If the data is insufficient, explain what is missing.
- Keep the answer concise.

OUTPUT RULES:
- Write in normal, natural English.
- Do not output JSON, dictionaries, or code.
- For yes/no questions, begin with Yes or No.
- If the question asks a yes/no question, begin with "Yes" or "No" and briefly explain why.
- Return only the final answer.
"""