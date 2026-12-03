# EduCDM_local.py

class CDM:
    """
    Base class for Cognitive Diagnosis Models.
    All specific NCD models inherit from this class.
    """
    def __init__(self):
        pass

    def train(self, *args, **kwargs):
        raise NotImplementedError("train method should be implemented in subclass.")

    def eval(self, *args, **kwargs):
        raise NotImplementedError("eval method should be implemented in subclass.")

    def save(self, filepath):
        raise NotImplementedError("save method should be implemented in subclass.")

    def load(self, filepath):
        raise NotImplementedError("load method should be implemented in subclass.")

    def get_embeddings(self):
        raise NotImplementedError("get_embeddings method should be implemented in subclass.")
