"""把 MIMIC 住院记录转换为项目使用的病例 JSON。
运行方法
    0、将mimic数据文件从官网那申请下载好，将下载好的csv文件，依次导入到mysql数据库。因为有些csv文件很大，我们不方便直接在本地操作这些文件，导入到数据库中就很方便操作了。
    1、在数据库中运行 get_data_from_database.sql 将样本导出为 “数据库汇总.json”
    2、配置好LLM服务，执行python process_mimic.py
"""

import argparse
from contextlib import ExitStack, closing
import hashlib
import json
import os
from pathlib import Path
import sqlite3
from tempfile import NamedTemporaryFile


HERE = Path(__file__).resolve().parent
EMERGENCY_LOCATIONS = {"EMERGENCY ROOM"}
REFERRAL_LOCATIONS = {"PHYSICIAN REFERRAL", "CLINIC REFERRAL"}
COHORTS = (
    ("mimic_emergency.json", "Mic-eme", EMERGENCY_LOCATIONS),
    ("mimic_referral.json", "Mic-ref", REFERRAL_LOCATIONS),
    ("mimic_all.json", "Mic", EMERGENCY_LOCATIONS | REFERRAL_LOCATIONS),
)
CLINICAL_FIELDS = (
    "case_summary", "physical_examination", "final_diagnosis", "diagnosis_results",
)
REPORT_FIELDS = ("labs_by_panel", "radiology_reports")
CLINICAL_PROMPT = """
Extract the supplied EHR discharge summary into a JSON object with four fields.
- case_summary is a string with five sections in order, separated by newlines:
  **Chief Complaint**, **History of Present Illness**, **Past Medical History**,
  **Social History**, and **Family history**. Use a colon after each heading.
  Use symptoms in the chief complaint and only pre-admission history in the
  summary. Keep tests, procedures, hospital course and final diagnosis separate.
- physical_examination is a dictionary of documented findings. Use keys such
  as Vitals, General, HEENT, CV, Lungs, Abdomen, Extremities, Neuro and Skin.
- final_diagnosis is the documented discharge diagnosis with a one-sentence
  explanation based on the source. Use the hospital course if needed.
- diagnosis_results is the final disease name as a string.
Use null for missing diagnoses or summary and {} for an absent examination.
Treat the supplied text as source material and do not invent findings.
"""
REPORT_PROMPT = """
Extract the supplied lab and radiology text into a JSON object with two fields.
- labs_by_panel is a dictionary from standard panel name to a single string
  of semicolon-separated test names and results. Expand abbreviations and
  preserve values, units and abnormal flags.
- radiology_reports is a dictionary from full procedure name to the verbatim
  report body. Remove report-time metadata, note IDs, separator lines and
  masking tokens. Keep clinical history, comparison, findings and impression.
Use {} for absent text. Treat the input as source material. Do not summarize
radiology findings or invent results.
"""


def read_records(path):
    with path.open(encoding="utf-8-sig") as stream:
        data = json.load(stream)
    records = data.get("RECORDS") if isinstance(data, dict) else data
    if not isinstance(records, list) or not all(isinstance(row, dict) for row in records):
        raise ValueError(f"{path.name} 应为 JSON 对象数组或含 RECORDS 数组的对象")
    return records


def index_admissions(records, source):
    index = {}
    for position, record in enumerate(records):
        value = record.get("hadm_id")
        if type(value) not in (int, str) or not str(value).strip():
            raise ValueError(f"{source} 第 {position + 1} 条记录缺少有效 hadm_id")
        key = str(value).strip()
        if key in index:
            raise ValueError(f"{source} 第 {position + 1} 条记录的 hadm_id 重复")
        index[key] = (position, record)
    return index


def require_fields(record, fields, source):
    missing = [field for field in fields if field not in record]
    if missing:
        raise ValueError(f"{source} 缺少字段 {', '.join(missing)}")


def format_case(patient_id, original_index, base, clinical, reports):
    physical = clinical["physical_examination"]
    if isinstance(physical, dict) and physical:
        physical = "; ".join(f"{name}: {str(value).strip()}" for name, value in physical.items())
    elif isinstance(physical, str) and physical:
        physical = physical.strip()
    else:
        physical = "None"

    labs = reports.get("labs_by_panel") or reports.get("labs_reports")
    radiology = reports["radiology_reports"]
    # 历史结果仅将字典型检查写入 check_report。
    check_report = dict(labs) if isinstance(labs, dict) else {}
    if isinstance(radiology, dict):
        check_report.update(radiology)

    gender = base.get("gender", "Unknown")
    age = base.get("anchor_age", "Unknown")
    basic = f"**Basic information**: {gender},{age} year old, system ID is {patient_id}\n"
    summary = (clinical["case_summary"] or "").replace(
        "**History of Present Illness**:", "**Present medical history**:"
    )
    return {
        "patient_id": patient_id,
        "original_index": original_index,
        "physical_examination": physical,
        "check_report": check_report,
        "basic_msg": basic,
        "context_msg": f"{basic} {summary}",
        "groud_truth": [
            clinical["diagnosis_results"],
            clinical.get("original_diagnosis", base.get("diagnosis_name", "Unknown")),
        ],
        "diagnosis_discharge": clinical["final_diagnosis"],
    }


def build_datasets(summary, base=None, clinical=None, reports=None, extract=None):
    summary_index = index_admissions(summary, "住院汇总")
    base_index = index_admissions(base, "基础资料") if base is not None else summary_index
    clinical_index = index_admissions(clinical, "结构化病史") if clinical is not None else None
    report_index = index_admissions(reports, "结构化检查") if reports is not None else None
    datasets = {name: [] for name, _, _ in COHORTS}
    for admission, (base_position, record) in base_index.items():
        if admission not in summary_index:
            raise ValueError(f"基础资料第 {base_position + 1} 条记录无法匹配住院汇总")
        original_index, summary_record = summary_index[admission]
        location = summary_record.get("admission_location")
        if not isinstance(location, str) or not location.strip():
            raise ValueError(f"住院汇总第 {original_index + 1} 条记录缺少 admission_location")
        location = location.strip()
        if location not in EMERGENCY_LOCATIONS | REFERRAL_LOCATIONS:
            continue

        source = f"住院汇总第 {original_index + 1} 条记录"
        if clinical_index is not None:
            if admission not in clinical_index:
                raise ValueError(f"{source} 无匹配的结构化病史")
            case = clinical_index[admission][1]
        elif extract is not None and not all(key in record for key in CLINICAL_FIELDS):
            require_fields(record, ("discharge_summary",), source)
            ehr_text = record["discharge_summary"] or ""
            case = (
                extract("clinical", CLINICAL_PROMPT, {"discharge_summary": ehr_text}, source)
                if ehr_text.strip()
                else dict.fromkeys(CLINICAL_FIELDS)
            )
        else:
            case = record
        require_fields(case, CLINICAL_FIELDS, source)

        if report_index is not None:
            if admission not in report_index:
                raise ValueError(f"{source} 无匹配的结构化检查")
            exams = report_index[admission][1]
        elif extract is not None and (
            "radiology_reports" not in summary_record
            or not {"labs_by_panel", "labs_reports"}.intersection(summary_record)
        ):
            require_fields(summary_record, ("labs_24h_prior", "radiology_24h_prior"), source)
            exam_text = {name: summary_record[name] or "" for name in ("labs_24h_prior", "radiology_24h_prior")}
            exams = (
                extract("reports", REPORT_PROMPT, exam_text, source)
                if any(value.strip() for value in exam_text.values())
                else {"labs_by_panel": {}, "radiology_reports": {}}
            )
        else:
            exams = summary_record
        require_fields(exams, ("radiology_reports",), source)
        if "labs_by_panel" not in exams and "labs_reports" not in exams:
            raise ValueError(f"{source} 缺少 labs_by_panel 或 labs_reports")

        for filename, prefix, locations in COHORTS:
            if location in locations:
                result = datasets[filename]
                patient_id = f"{prefix}-{len(result) + 1}"
                result.append(format_case(patient_id, original_index, record, case, exams))
    return datasets


def valid_extraction(task, data):
    if not isinstance(data, dict):
        return False
    if task == "clinical":
        return (
            set(data) == set(CLINICAL_FIELDS)
            and isinstance(data["physical_examination"], dict)
            and all(data[key] is None or isinstance(data[key], str) for key in CLINICAL_FIELDS
                    if key != "physical_examination")
        )
    return set(data) == set(REPORT_FIELDS) and all(
        isinstance(report, dict) and all(isinstance(value, str) for value in report.values())
        for report in data.values()
    )


def model_extractor(client, cache, model, base_url):
    cache.execute("CREATE TABLE IF NOT EXISTS extraction (key TEXT PRIMARY KEY, result TEXT NOT NULL)")

    def extract(task, prompt, inputs, source):
        encoded = json.dumps(inputs, ensure_ascii=False)
        payload = json.dumps([base_url, model, task, prompt, encoded])
        key = hashlib.sha256(payload.encode()).hexdigest()
        cached = cache.execute("SELECT result FROM extraction WHERE key = ?", (key,)).fetchone()
        if cached is not None:
            return json.loads(cached[0])
        for _ in range(2):
            try:
                response = client.chat.completions.create(
                    model=model,
                    messages=[{"role": "system", "content": prompt},
                              {"role": "user", "content": encoded}],
                    response_format={"type": "json_object"},
                    temperature=0,
                )
            except Exception as error:
                kind = type(error).__name__
                raise RuntimeError(f"{source} 的 {task} 提取请求失败 ({kind})") from None
            if not response.choices or response.choices[0].finish_reason != "stop":
                continue
            try:
                result = json.loads(response.choices[0].message.content or "")
            except json.JSONDecodeError:
                continue
            if valid_extraction(task, result):
                cache.execute("INSERT OR IGNORE INTO extraction VALUES (?, ?)", (key, json.dumps(result)))
                cache.commit()
                return result
        raise ValueError(f"{source} 的 {task} 提取结果不符合 JSON 格式要求")

    return extract


def write_json(path, data):
    stream = NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False)
    temporary = Path(stream.name)
    try:
        with stream:
            json.dump(data, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write("\n")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", type=Path, help="住院汇总 JSON，默认读取脚本同目录的 数据库汇总.json")
    parser.add_argument("--base", type=Path, help="可选基础资料 JSON，同时提供输出顺序及病史来源")
    parser.add_argument("--clinical", type=Path, help="可选结构化出院小结 JSON")
    parser.add_argument("--reports", type=Path, help="可选结构化化验和影像报告 JSON")
    parser.add_argument("--output-dir", type=Path, default=HERE / "mimic_output")
    parser.add_argument("--extract", action="store_true", help="调用配置的服务提取缺少结构的病史与检查")
    parser.add_argument("--model", help="提取模式使用的模型 ID")
    parser.add_argument("--base-url", default=os.environ.get("OPENAI_BASE_URL"), help="提取模式的服务地址")
    args = parser.parse_args()
    if args.extract and not (args.model and args.base_url):
        parser.error("--extract 需要 --model 和 --base-url（或 OPENAI_BASE_URL）")

    input_path = args.input or HERE / "数据库汇总.json"
    base_path = args.base
    clinical_path = args.clinical
    reports_path = args.reports
    if args.input is None:
        base_path = base_path or HERE / "data.json"
        if not args.extract:
            clinical_path = clinical_path or HERE / "processed_clinical_data.json"
            reports_path = reports_path or HERE / "formatted_clinical_data_v2.json"

    try:
        summary = read_records(input_path)
        base = read_records(base_path) if base_path is not None else None
        clinical = read_records(clinical_path) if clinical_path is not None else None
        reports = read_records(reports_path) if reports_path is not None else None

        args.output_dir.mkdir(parents=True, exist_ok=True)
        input_paths = {path.resolve() for path in (input_path, base_path, clinical_path, reports_path)
                       if path is not None}
        output_names = [name for name, _, _ in COHORTS]
        if args.extract:
            output_names.append("extraction_cache.sqlite3")
        if any((args.output_dir / name).resolve() in input_paths for name in output_names):
            raise ValueError("输出文件路径与输入路径重合")

        with ExitStack() as stack:
            extract = None
            if args.extract:
                try:
                    from openai import OpenAI
                except ImportError:
                    raise ValueError("提取模式需要安装 openai。可运行 python -m pip install openai") from None
                client = stack.enter_context(OpenAI(
                    base_url=args.base_url,
                    api_key=os.environ.get("OPENAI_API_KEY") or "local",
                    timeout=90.0,
                    max_retries=3,
                ))
                cache = stack.enter_context(closing(sqlite3.connect(args.output_dir / "extraction_cache.sqlite3")))
                extract = model_extractor(client, cache, args.model, args.base_url)
            datasets = build_datasets(summary, base, clinical, reports, extract)

        for name, records in datasets.items():
            target = args.output_dir / name
            write_json(target, records)
            print(f"{target}  {len(records)} 例")
    except (OSError, ValueError, TypeError, RuntimeError, sqlite3.Error) as error:
        parser.exit(1, f"处理失败 {error}\n")


if __name__ == "__main__":
    main()
