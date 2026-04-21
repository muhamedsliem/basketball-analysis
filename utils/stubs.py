import os
import pickle

def save_stubs(stubs_path,object):
    if not os.path.exists(os.path.dirname(stubs_path)):
        os.mkdir(os.path.dirname(stubs_path))
    if stubs_path is not None:
        with open(stubs_path,"wb") as w:
            pickle.dump(object,w)
def load_stubs(read_from_stub,stub_path):
    if read_from_stub and stub_path is not None and os.path.exists(stub_path):
        with open (stub_path,"rb") as r:
            object=pickle.load(r)
            return object
    return None






