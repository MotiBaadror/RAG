import json

from llama_index.core import Settings, Response, StorageContext, load_index_from_storage
from llama_index.core.evaluation import EvaluationResult
from llama_index.embeddings.huggingface import HuggingFaceEmbedding

from chatmodel import get_chat_model
from dir_configs import add_rootpath
from evaluators.ff_evaluator import FFEvaluator
from exp.qna_doc.entrypoint import get_response_obj_loaded
from mcp_servers.rag_config import BaseRagConfig


def test_ff_evaluate():
    Settings.llm = get_chat_model()
    Settings.embed_model = HuggingFaceEmbedding(model_name="sentence-transformers/all-MiniLM-L6-v2")
    rag_config = BaseRagConfig(
        dataset_name='qna_data_300_sample',
        csv_file=add_rootpath('data/qa_data/qa_data_300_sample.csv')
    )
    storage_context = StorageContext.from_defaults(persist_dir=rag_config.persist_dir)
    index = load_index_from_storage(storage_context=storage_context)
    engine = index.as_query_engine()

    query = "What is capital of India"
    response = engine.query(query)

    print("response",response)
    print('source ',response.source_nodes[0].node.text[:1000])
    evaluator = FFEvaluator(llm=Settings.llm)
    eval_result = evaluator.evaluate(
        query=query,
        response= response
    )
    assert isinstance(eval_result, EvaluationResult)
    print('eval result',eval_result)

def test_format_response():
    data = {'answer':{'_meta': None, 'content': [{'type': 'text', 'text': '{"response":"Wilhelm Röntgen","source_nodes":[{"node":{"id_":"fcc9b752-0fda-4269-8ea2-c199e8d3bba1","embedding":null,"extra_info":{"title":"Nobel Prize in Physics"},"excluded_embed_metadata_keys":[],"excluded_llm_metadata_keys":[],"relationships":{"1":{"node_id":"42985f4b-6ead-4809-85e9-70478b4b3baf","node_type":"4","metadata":{"title":"Nobel Prize in Physics"},"hash":"b26cf9014a65119ef2f307ad1a512584066ed11dc73353bd2830bc73b8576a9a","class_name":"RelatedNodeInfo"}},"metadata_template":"{key}: {value}","metadata_seperator":"\\n","text":"Nobel Prize in Physics The Nobel Prize in Physics () is a yearly award given by the Royal Swedish Academy of Sciences for those who have made the most outstanding contributions for mankind in the field of physics. It is one of the five Nobel Prizes established by the will of Alfred Nobel in 1895 and awarded since 1901; the others being the Nobel Prize in Chemistry, Nobel Prize in Literature, Nobel Peace Prize, and Nobel Prize in Physiology or Medicine. The first Nobel Prize in Physics was awarded to physicist Wilhelm Röntgen in recognition of the extraordinary services he","mimetype":"text/plain","start_char_idx":0,"end_char_idx":578,"text_template":"{metadata_str}\\n\\n{content}","class_name":"TextNode"},"score":0.7992953444012196,"class_name":"NodeWithScore"},{"node":{"id_":"c717a4e3-24e4-4201-8a47-782fcc66c06a","embedding":null,"extra_info":{"title":"Nobel Prize in Physics"},"excluded_embed_metadata_keys":[],"excluded_llm_metadata_keys":[],"relationships":{"1":{"node_id":"1e948406-5b7d-46ba-b857-fac5853cd06c","node_type":"4","metadata":{"title":"Nobel Prize in Physics"},"hash":"540ae6d4ea13684957938146d55e25cda7b0e0278fdc3ea3dce3c32096711050","class_name":"RelatedNodeInfo"}},"metadata_template":"{key}: {value}","metadata_seperator":"\\n","text":"receive a diploma, a medal and a document confirming the prize amount. Nobel Prize in Physics The Nobel Prize in Physics () is a yearly award given by the Royal Swedish Academy of Sciences for those who have made the most outstanding contributions for mankind in the field of physics. It is one of the five Nobel Prizes established by the will of Alfred Nobel in 1895 and awarded since 1901; the others being the Nobel Prize in Chemistry, Nobel Prize in Literature, Nobel Peace Prize, and Nobel Prize in Physiology or Medicine. The first Nobel Prize in Physics was","mimetype":"text/plain","start_char_idx":0,"end_char_idx":564,"text_template":"{metadata_str}\\n\\n{content}","class_name":"TextNode"},"score":0.790084073309137,"class_name":"NodeWithScore"}],"metadata":{"fcc9b752-0fda-4269-8ea2-c199e8d3bba1":{"title":"Nobel Prize in Physics"},"c717a4e3-24e4-4201-8a47-782fcc66c06a":{"title":"Nobel Prize in Physics"}}}', 'annotations': None, '_meta': None}], 'structuredContent': {'response': 'Wilhelm Röntgen', 'source_nodes': [{'node': {'id_': 'fcc9b752-0fda-4269-8ea2-c199e8d3bba1', 'embedding': None, 'extra_info': {'title': 'Nobel Prize in Physics'}, 'excluded_embed_metadata_keys': [], 'excluded_llm_metadata_keys': [], 'relationships': {'1': {'node_id': '42985f4b-6ead-4809-85e9-70478b4b3baf', 'node_type': '4', 'metadata': {'title': 'Nobel Prize in Physics'}, 'hash': 'b26cf9014a65119ef2f307ad1a512584066ed11dc73353bd2830bc73b8576a9a', 'class_name': 'RelatedNodeInfo'}}, 'metadata_template': '{key}: {value}', 'metadata_seperator': '\n', 'text': 'Nobel Prize in Physics The Nobel Prize in Physics () is a yearly award given by the Royal Swedish Academy of Sciences for those who have made the most outstanding contributions for mankind in the field of physics. It is one of the five Nobel Prizes established by the will of Alfred Nobel in 1895 and awarded since 1901; the others being the Nobel Prize in Chemistry, Nobel Prize in Literature, Nobel Peace Prize, and Nobel Prize in Physiology or Medicine. The first Nobel Prize in Physics was awarded to physicist Wilhelm Röntgen in recognition of the extraordinary services he', 'mimetype': 'text/plain', 'start_char_idx': 0, 'end_char_idx': 578, 'text_template': '{metadata_str}\n\n{content}', 'class_name': 'TextNode'}, 'score': 0.7992953444012196, 'class_name': 'NodeWithScore'}, {'node': {'id_': 'c717a4e3-24e4-4201-8a47-782fcc66c06a', 'embedding': None, 'extra_info': {'title': 'Nobel Prize in Physics'}, 'excluded_embed_metadata_keys': [], 'excluded_llm_metadata_keys': [], 'relationships': {'1': {'node_id': '1e948406-5b7d-46ba-b857-fac5853cd06c', 'node_type': '4', 'metadata': {'title': 'Nobel Prize in Physics'}, 'hash': '540ae6d4ea13684957938146d55e25cda7b0e0278fdc3ea3dce3c32096711050', 'class_name': 'RelatedNodeInfo'}}, 'metadata_template': '{key}: {value}', 'metadata_seperator': '\n', 'text': 'receive a diploma, a medal and a document confirming the prize amount. Nobel Prize in Physics The Nobel Prize in Physics () is a yearly award given by the Royal Swedish Academy of Sciences for those who have made the most outstanding contributions for mankind in the field of physics. It is one of the five Nobel Prizes established by the will of Alfred Nobel in 1895 and awarded since 1901; the others being the Nobel Prize in Chemistry, Nobel Prize in Literature, Nobel Peace Prize, and Nobel Prize in Physiology or Medicine. The first Nobel Prize in Physics was', 'mimetype': 'text/plain', 'start_char_idx': 0, 'end_char_idx': 564, 'text_template': '{metadata_str}\n\n{content}', 'class_name': 'TextNode'}, 'score': 0.790084073309137, 'class_name': 'NodeWithScore'}], 'metadata': {'fcc9b752-0fda-4269-8ea2-c199e8d3bba1': {'title': 'Nobel Prize in Physics'}, 'c717a4e3-24e4-4201-8a47-782fcc66c06a': {'title': 'Nobel Prize in Physics'}}}, 'isError': False}}
    # out_dict = json.loads(output['content'][0]['text'])
    # print(out_dict)
    # response_formatted = Response(**out_dict)
    # print(response_formatted)
    Settings.llm = get_chat_model()
    Settings.embed_model = HuggingFaceEmbedding(model_name="sentence-transformers/all-MiniLM-L6-v2")
    response_obj = get_response_obj_loaded(data=data)
    print('str result ', str(response_obj))
    evaluator = FFEvaluator(llm=Settings.llm)
    eval_result = evaluator.evaluate_response(query='What is capital of India', response=response_obj)
    print(eval_result)

