from dir_configs import add_rootpath
from exp.qna_doc.config import QNADocConfig
from exp.qna_doc.entrypoint import run_experiment


def do_work():
    config = QNADocConfig(
        exp_name='qna_doc_sample300',
        qna_file=add_rootpath('data/qa_data/qa_data_300_sample.csv'),
        out_dir=add_rootpath('data/results')
    )
    run_experiment(config=config)


if __name__ == '__main__':
    do_work()