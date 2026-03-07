from dir_configs import add_rootpath
from feature_engineering.read_qna_data import read_data


def do_work():
    file_path = add_rootpath('data/qa_data/nq-open-10_total_documents_gold_at_0.jsonl')
    out_file = add_rootpath('data/qa_data/qa_data_300_sample.csv')
    read_data(file_path=file_path, outfile=out_file, sample_size=300)


if __name__ == '__main__':
    do_work()