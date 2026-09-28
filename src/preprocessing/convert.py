import zipfile
import json
import csv
import os


zip_file = "dataset/data.zip"
extract_folder = "dataset/extracted"
json_file = extract_folder + "/CUADv1.json"
csv_file = "dataset/raw/cuad_clean.csv"


# Create folders
os.makedirs(extract_folder, exist_ok=True)
os.makedirs("dataset/raw", exist_ok=True)


# Extract CUAD dataset
with zipfile.ZipFile(zip_file, "r") as zip:
    zip.extractall(extract_folder)


# Load CUAD JSON
with open(json_file, "r", encoding="utf-8") as file:
    data = json.load(file)


rows = []


for contract in data["data"]:

    contract_name = contract["title"]

    for paragraph in contract["paragraphs"]:

        context = paragraph["context"]

        for qa in paragraph["qas"]:

            question = qa["question"]

            # Extract CUAD category from the question
            start_quote = question.find('"')
            end_quote = question.find('"', start_quote + 1)

            if start_quote != -1 and end_quote != -1:

                clause_type = question[
                    start_quote + 1:end_quote
                ]

            else:

                clause_type = None

            # Process every answer
            for answer in qa["answers"]:

                clause_text = answer.get("text")
                answer_start = answer.get("answer_start")

                # Keep empty values as None
                if clause_text == "":
                    clause_text = None

                if answer_start is None:
                    answer_end = None
                else:
                    answer_end = answer_start + len(clause_text)

                rows.append([
                    contract_name,
                    clause_type,
                    clause_text,
                    answer_start,
                    answer_end
                ])


# Write CSV
with open(
    csv_file,
    "w",
    newline="",
    encoding="utf-8"
) as file:

    writer = csv.writer(file)

    writer.writerow([
        "contract_id",
        "clause_type",
        "clause_text",
        "answer_start",
        "answer_end"
    ])

    writer.writerows(rows)


print("CSV created successfully!")
print("Total rows:", len(rows))
print("File:", csv_file)