import json

import pandas as pd
import requests
from llama_index.core import Settings, Response
from llama_index.core.schema import TextNode, NodeWithScore
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from tqdm import tqdm

from chatmodel import get_chat_model
from evaluators.ff_evaluator import FFEvaluator
from exp.qna_doc.config import QNADocConfig


def get_response_obj_loaded(data):
    # data = response.json()
    rag_result = data.get('answer')
    raw_dict = json.loads(rag_result['content'][0]['text'])

    # 2. Manually reconstruct the source_nodes list
    reconstructed_nodes = []
    for node_dict in raw_dict.get("source_nodes", []):
        # Extract the nested node data
        inner_node = node_dict.get("node", {})

        # Create the actual TextNode object
        text_node = TextNode(
            text=inner_node.get("text", ""),
            id_=inner_node.get("id_", ""),
            metadata=inner_node.get("extra_info", {})  # LlamaIndex serializes metadata as extra_info
        )

        # Wrap it in a NodeWithScore object
        node_with_score = NodeWithScore(
            node=text_node,
            score=node_dict.get("score", 0.0)
        )
        reconstructed_nodes.append(node_with_score)

    # 3. Create the final Response object
    response_obj = Response(
        response=raw_dict.get("response", ""),
        source_nodes=reconstructed_nodes,
        metadata=raw_dict.get("metadata", {})
    )
    return response_obj

def run_experiment(config: QNADocConfig):
    results = []
    total_passing = 0
    df = pd.read_csv(config.qna_file)
    unique_questions = df.question.unique().tolist()
    Settings.llm = get_chat_model()
    Settings.embed_model = HuggingFaceEmbedding(model_name="sentence-transformers/all-MiniLM-L6-v2")
    evaluator = FFEvaluator(llm=Settings.llm)
    for question in tqdm( unique_questions):
        response = requests.post(
            "http://localhost:8080/ask",
            params={"question": question}
        )
        data = response.json()
        response_obj = get_response_obj_loaded(data=data)
        eval_result = evaluator.evaluate_response(query=question,response= response_obj)
        if eval_result.passing:
            total_passing +=1
        # print('eval result ', eval_result)
        results.append(eval_result.dict())
        # break
    faithfulness_score =total_passing/len(question)

    with open(config.out_dir+'/scores.json','w') as f:
        json.dump([{'faithfulness_score':faithfulness_score, 'total_questions':len(unique_questions), 'Total Passed': total_passing}],f, indent=4)
    with open(config.out_dir+'/answers_and_eval_result.json','w') as f:
        json.dump(results,f, indent=4)


