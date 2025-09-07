import re
import ast
import pandas as pd

from typing import List
from concurrent.futures import ThreadPoolExecutor

#from langchain_openai import ChatOpenAI
from langchain.chat_models import ChatOpenAI
from sklearn.metrics import classification_report, accuracy_score
from methods.prompting_templates import STANDARD_TEMPLATE, COT_TEMPLATE, SPECIAL_COT_TEMPLATE, \
    COT_TEMPLATE_SINGLE_EVIDENCE, SPECIAL_COT_TEMPLATE_SINGLE_EVIDENCE



class VietnameseFactCheckPrompting:
    """
    Solve VietnameseFactChecking by Prompting Methods
    """

    def __init__(self, model_name="gemma-3-27b", temperature=0.3, case="multi_evidences"):
        self.llm = ChatOpenAI(model=model_name, temperature=temperature)
        self.case = case # Use single_evidence or multi_evidences
    
    def fact_check_by_prompt(self, df, i, method="standard"):
        """
        Fact checking by Prompting
        Methods: standard, CoT, special_CoT
        """
        if self.case == "single_evidence":
            template_uses = [COT_TEMPLATE_SINGLE_EVIDENCE, SPECIAL_COT_TEMPLATE_SINGLE_EVIDENCE]
        else:
            template_uses = [COT_TEMPLATE, SPECIAL_COT_TEMPLATE]
        
        claim, evidences = self.extract_input(df, i)
        if method == "standard":
            prompt = STANDARD_TEMPLATE.format(claim=claim, evidences=evidences)
        elif method == "CoT":
            prompt = template_uses[0].format(claim=claim, evidences=evidences)
        elif method == "special_CoT":
            prompt = template_uses[1].format(claim=claim, evidences=evidences)
        
        response = self.llm.invoke(prompt)
        prediction, explanation = self.extract_prediction_from_response(response)

        return {"origin_idx": i, "index": df.loc[i, "index"], "claim": claim, 
                "evidences": evidences,
                 method + "_pred": prediction, 
                 method + "_explanation": explanation,
                "label": int(df.loc[i, "labels"])}

    def get_predictions(self, df, method="standard", max_workers=10):
        """ 
        Get FactCheck Predictions on the entire dataset
        """
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = [executor.submit(self.fact_check_by_prompt, df, i, method=method) for i in range(len(df))]
            results = [future.result() for future in futures]

        return results

    def evaluation(self, prediction_results, method="standard"):
        labels = [x["label"] for x in prediction_results]
        predictions = [x[method + "_pred"] for x in prediction_results]

        print("Classification report: ")
        print(classification_report(
            labels, predictions, target_names=["Support", "Refute", "NEI"], digits=4))
        print("Accuracy score:")
        print(accuracy_score(labels, predictions))

    def extract_input(self, df, i):
        """
        Extract claim and evidences from DataFrame by index
        """
        claim = df.loc[i, "Statement"]
        if self.case == "single_evidence":
            evidences = df.loc[i, "Evidence"]
        else:
            evidences = ast.literal_eval(df.loc[i, "Evidence_List"])
            evidences = "\n".join([f"Evidence {i+1}: {evidence}"
                            for i, evidence in enumerate(evidences)])

        return claim, evidences
    
    def extract_prediction_from_response(self, response):
        """
        Extract label from response
        """
        text = response.content.strip()
        label_match = re.search(r'LABEL:\s*(\d+)', text)
        label = int(label_match.group(1)) if label_match else -1
        explanation_match = re.search(r'Explanation:\s*(.*?)\s*LABEL:', text, re.DOTALL)
        explanation = explanation_match.group(1).strip() if explanation_match else ""
        return label, explanation
