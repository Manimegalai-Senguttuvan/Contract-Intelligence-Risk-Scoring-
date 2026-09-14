import zipfile
import json
import csv
import os

zip_file = "dataset/data.zip"
extract_folder = "dataset/extracted"
json_file = extract_folder + "/CUADv1.json"
csv_file = "dataset/cuad_clean.csv"

with zipfile.ZipFile(zip_file, "r") as zip:
    zip.extractall(extract_folder)

with open(json_file, "r", encoding="utf-8") as file:
    data = json.load(file)

rows = []

for contract in data["data"]:

    contract_name = contract["title"]

    for paragraph in contract["paragraphs"]:

        for qa in paragraph["qas"]:

            question = qa["question"]

            start = question.find('"')
            end = question.find('"', start + 1)

            clause_type = question[start + 1:end]

            for answer in qa["answers"]:

                clause_text = answer["text"]

                rows.append([
                    contract_name,
                    clause_type,
                    clause_text
                ])

with open(csv_file, "w", newline="", encoding="utf-8") as file:

    writer = csv.writer(file)

    writer.writerow([
        "contract_id",
        "clause_type",
        "clause_text"
    ])

    writer.writerows(rows)

print("CSV created successfully!")
print("Total rows:", len(rows))
print("File:", csv_file)