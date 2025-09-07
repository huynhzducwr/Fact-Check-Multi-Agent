import re
import ast
import pandas as pd
import os
from typing import List
from concurrent.futures import ThreadPoolExecutor

from langchain_google_genai import ChatGoogleGenerativeAI
from sklearn.metrics import classification_report, accuracy_score

from methods.prompting_templatesGemini import (
    STANDARD_TEMPLATE_GEMINI, COT_TEMPLATE_GEMINI, SPECIAL_COT_TEMPLATE_GEMINI,
    COT_TEMPLATE_SINGLE_EVIDENCE_GEMINI, SPECIAL_COT_TEMPLATE_SINGLE_EVIDENCE_GEMINI
)


class VietnameseFactCheckPromptingGemini:
    """
    Solve Vietnamese Fact Checking using Gemini with prompting methods
    """

    def __init__(self, model_name="gemma-3-27b-it", temperature=0.0, case="multi_evidences"):
        self.llm = ChatGoogleGenerativeAI(model=model_name, temperature=temperature,google_api_key=os.getenv("GOOGLE_API_KEY"))  # Replace with correct wrapper
        self.case = case  # "single_evidence" or "multi_evidences"
    
    def fact_check_by_prompt(self, df, i, method="standard"):
        """
        Run fact-checking for a given row using the selected prompting method.
        """
        if self.case == "single_evidence":
            template_uses = [COT_TEMPLATE_SINGLE_EVIDENCE_GEMINI, SPECIAL_COT_TEMPLATE_SINGLE_EVIDENCE_GEMINI]
        else:
            template_uses = [COT_TEMPLATE_GEMINI, SPECIAL_COT_TEMPLATE_GEMINI]

        claim, evidences = self.extract_input(df, i)

        if method == "standard":
            prompt = STANDARD_TEMPLATE_GEMINI.format(claim=claim, evidences=evidences)
        elif method == "CoT":
            prompt = template_uses[0].format(claim=claim, evidences=evidences)
        elif method == "special_CoT":
            prompt = template_uses[1].format(claim=claim, evidences=evidences)
        else:
            raise ValueError("Invalid method. Choose from 'standard', 'CoT', 'special_CoT'.")

        # Invoke Gemini LLM
        response = self.llm.invoke(prompt)
        prediction = self.extract_prediction_from_response(response)

        return {
            "origin_idx": i,
            "index": df.loc[i, "index"],
            "claim": claim,
            "evidences": evidences,
            method + "_pred": prediction,
            "label": int(df.loc[i, "labels"])
        }

    def get_predictions(self, df, method="standard", max_workers=10):
        """
        Run fact-checking on all rows in the DataFrame.
        """ 
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = [executor.submit(self.fact_check_by_prompt, df, i, method=method) for i in range(len(df))]
            results = [future.result() for future in futures]
        return results

        
        
    def evaluation(self, prediction_results, method="standard"):
        """
        Evaluate predictions with classification metrics.
        """
        labels = [x["label"] for x in prediction_results]
        predictions = [x[method + "_pred"] for x in prediction_results]

        print("Classification Report:")
        print(classification_report(labels, predictions, target_names=["Support", "Refute", "NEI"], digits=4))
        print("Accuracy Score:")
        print(accuracy_score(labels, predictions))

    def extract_input(self, df, i):
        """
        Extract claim and evidence(s) from a row.
        Always use the 'Evidence' column, even in multi-evidence case.
        """
        import ast
        claim = df.loc[i, "Statement"]
        evidences = df.loc[i, "Evidence"]

        # Nếu dữ liệu evidence đang là chuỗi list (["...", "..."]), cần chuyển lại thành list
        if isinstance(evidences, str) and evidences.startswith("["):
            evidences = ast.literal_eval(evidences)
        
        if isinstance(evidences, list):
            evidences = "\n".join([f"Evidence {idx + 1}: {e}" for idx, e in enumerate(evidences)])
        else:
            evidences = str(evidences)  # fallback nếu là string thuần
        return claim, evidences

    def extract_prediction_from_response(self, response):
        """
        Extract predicted label (0/1/2) from Gemini's response.
        """
        if isinstance(response, str):
            content = response
        else:
        # LangChain's ChatGoogleGenerativeAI returns an AIMessage with `.content`
            content = getattr(response, "content", str(response))

        # Tìm nhãn trong phản hồi có định dạng LABEL: x
             


        label_pattern = r'LABEL:\s*(\d+)'
        match = re.search(label_pattern, content)
        if match:
            return int(match.group(1))
        return None

