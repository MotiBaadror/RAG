from llama_index.core.evaluation import FaithfulnessEvaluator


class FFEvaluator:
    def __init__(self, llm):
        self.evaluator = FaithfulnessEvaluator(llm=llm)

    def evaluate_response(self, query,response):
        return self.evaluator.evaluate_response(
            query=query,
            response=response
        )