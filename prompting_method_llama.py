import re
import ast
import pandas as pd

from groq import Groq
from typing import List
from concurrent.futures import ThreadPoolExecutor
from sklearn.metrics import classification_report, accuracy_score

from methods.prompting_templatesLlama import (
    STANDARD_TEMPLATE_LLAMA,
    COT_TEMPLATE_LLAMA,
    SPECIAL_COT_TEMPLATE_LLAMA,
    COT_TEMPLATE_SINGLE_EVIDENCE_LLAMA,
    SPECIAL_COT_TEMPLATE_SINGLE_EVIDENCE_LLAMA
)

class VietnameseFactCheckPrompting:
    """
    Fact-checking tiếng Việt sử dụng LLaMA 3.3-70B qua Groq SDK
    """

    def __init__(self, model_name="llama3-8b-8192", case="multi_evidences", groq_api_key="", temperature=0):
        self.case = case
        self.model_name = model_name
        self.temperature = temperature
        self.client = Groq(api_key=groq_api_key)

    def fact_check_by_prompt(self, df, i, method="standard"):
        if self.case == "single_evidence":
            template_uses = [COT_TEMPLATE_SINGLE_EVIDENCE_LLAMA, SPECIAL_COT_TEMPLATE_SINGLE_EVIDENCE_LLAMA]
        else:
            template_uses = [COT_TEMPLATE_LLAMA, SPECIAL_COT_TEMPLATE_LLAMA]

        claim, evidences = self.extract_input(df, i)

        if method == "standard":
            prompt = STANDARD_TEMPLATE_LLAMA.format(claim=claim, evidences=evidences)
        elif method == "CoT":
            prompt = template_uses[0].format(claim=claim, evidences=evidences)
        elif method == "special_CoT":
            prompt = template_uses[1].format(claim=claim, evidences=evidences)

        try:
            response = self.client.chat.completions.create(
                model=self.model_name,
                temperature=self.temperature,
                max_tokens=256,
                messages=[
                    {
                        "role": "system",
                        "content": "You are a helpful assistant that performs Vietnamese fact-checking. Return the label in the form: LABEL: 0 (Support), LABEL: 1 (Refute), or LABEL: 2 (NEI)."
                    },
                    {
                        "role": "user",
                        "content": prompt
                    }
                ]
            )

            output = response.choices[0].message.content

        except Exception as e:
            print(f"[ERROR] Response error at index {i}: {e}")
            output = ""

        prediction = self.extract_prediction_from_response(output)

        return {
            "origin_idx": i,
            "index": df.loc[i, "index"],
            "claim": claim,
            "evidences": evidences,
            method + "_pred": prediction,
            "label": int(df.loc[i, "labels"])
        }

    def get_predictions(self, df, method="standard", max_workers=1):
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = [executor.submit(self.fact_check_by_prompt, df, i, method=method) for i in range(len(df))]
            results = [future.result() for future in futures]
        return results

    def evaluation(self, prediction_results, method="standard"):
        labels = [x["label"] for x in prediction_results]
        predictions = [x[method + "_pred"] for x in prediction_results]

        print("Classification report:")
        print(classification_report(labels, predictions, target_names=["Support", "Refute", "NEI"], digits=4))
        print("Accuracy score:")
        print(accuracy_score(labels, predictions))

    def extract_input(self, df, i):
        claim = df.loc[i, "Statement"]
        if self.case == "single_evidence":
            evidences = df.loc[i, "Evidence"]
        else:
            evidences = ast.literal_eval(df.loc[i, "Evidence_List"])
            evidences = "\n".join([f"Evidence {i+1}: {e}" for i, e in enumerate(evidences)])
        return claim, evidences

    def extract_prediction_from_response(self, response_text):
        label_pattern = r'LABEL:\s*(\d+)'
        match = re.search(label_pattern, response_text)
        if match:
            return int(match.group(1))
        return None
