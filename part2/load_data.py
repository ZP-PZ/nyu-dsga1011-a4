import os, random, re, string
from collections import Counter
from tqdm import tqdm
import pickle

from torch.utils.data import Dataset, DataLoader
from torch.nn.utils.rnn import pad_sequence

from transformers import T5TokenizerFast
import torch

PAD_IDX = 0
DEFAULT_NUM_WORKERS = 0
SQL_LESS_THAN_PLACEHOLDER = "SQLLESS"

class T5Dataset(Dataset):

    def __init__(self, data_folder, split):
        '''
        Skeleton for the class for performing data processing for the T5 model.

        Some tips for implementation:
            * You should be using the 'google-t5/t5-small' tokenizer checkpoint to tokenize both
              the encoder and decoder output. 
            * You want to provide the decoder some beginning of sentence token. Any extra-id on the
              T5Tokenizer should serve that purpose.
            * Class behavior should be different on the test set.
        '''
        # TODO

        self.tokenizer = T5TokenizerFast.from_pretrained('google-t5/t5-small')
        self.data = self.process_data(data_folder, split, self.tokenizer)


    def process_data(self, data_folder, split, tokenizer):
        # TODO
        start_id = tokenizer.convert_tokens_to_ids("<extra_id_0>")


        # actual preprocessing
        nl = load_lines(os.path.join(data_folder, f"{split}.nl"))
        # actual preprocessing


        nl_ids = tokenizer(nl, padding=False)["input_ids"]

        if split != "test":


            # actual preprocessing
            sql = load_lines(os.path.join(data_folder, f"{split}.sql"))
            # The T5 tokenizer maps "<" to its unknown token.
            sql_for_tokenizer = [query.replace("<", SQL_LESS_THAN_PLACEHOLDER) for query in sql]
            # actual preprocessing


            sql_ids = tokenizer(sql_for_tokenizer, padding=False)["input_ids"]

            decoder_target = sql_ids
            decoder_input = [
                [start_id] + query_ids[:-1] for query_ids in sql_ids
            ]

            return list(zip(nl_ids, decoder_input, decoder_target, strict=True))
        
        else:
            return [(question_ids, [start_id]) for question_ids in nl_ids]

        
    
    def __len__(self):
        # TODO

        return len(self.data)
    

    def __getitem__(self, idx):
        # TODO

        return self.data[idx]

        

def normal_collate_fn(batch):
    '''
    Collation function to perform dynamic padding for training and evaluation with the
    development or validation set.

    Inputs:
        * batch (List[Any]): batch is a list of length batch_size, where each index contains what
                             the dataset __getitem__ function returns.

    Returns: To be compatible with the provided training loop, you should be returning
        * encoder_ids: The input ids of shape BxT to be fed into the T5 encoder.
        * encoder_mask: Mask of shape BxT associated with padding tokens in the encoder input
        * decoder_inputs: Decoder input ids of shape BxT' to be fed into T5 decoder.
        * decoder_targets: The target tokens with which to train the decoder (the tokens following each decoder input)
        * initial_decoder_inputs: The very first input token to be decoder (only to be used in evaluation)
    '''
    # TODO

    nl_ids, decoder_input, decoder_target = zip(*batch)

    encoder_ids = pad_sequence(
        [torch.tensor(ids, dtype=torch.long) for ids in nl_ids],
        batch_first=True,
        padding_value=PAD_IDX
    )
    encoder_mask = (encoder_ids != PAD_IDX).long()
    decoder_inputs = pad_sequence(
        [torch.tensor(ids, dtype=torch.long) for ids in decoder_input],
        batch_first=True,
        padding_value=PAD_IDX
    )
    decoder_targets = pad_sequence(
        [torch.tensor(ids, dtype=torch.long) for ids in decoder_target],
        batch_first=True,
        padding_value=PAD_IDX
    )
    initial_decoder_inputs = decoder_inputs[:, :1]


    return encoder_ids, encoder_mask, decoder_inputs, decoder_targets, initial_decoder_inputs



def test_collate_fn(batch):
    '''
    Collation function to perform dynamic padding for inference on the test set.

    Inputs:
        * batch (List[Any]): batch is a list of length batch_size, where each index contains what
                             the dataset __getitem__ function returns.

    Recommended returns: 
        * encoder_ids: The input ids of shape BxT to be fed into the T5 encoder.
        * encoder_mask: Mask of shape BxT associated with padding tokens in the encoder input
        * initial_decoder_inputs: The very first input token to be decoder (only to be used in evaluation)
    '''
    # TODO

    nl_ids, starter_id = zip(*batch)
    
    encoder_ids = pad_sequence(
        [torch.tensor(ids, dtype=torch.long) for ids in nl_ids],
        batch_first=True,
        padding_value=PAD_IDX
    )
    encoder_mask = (encoder_ids != PAD_IDX).long()
    initial_decoder_inputs = torch.tensor(starter_id, dtype=torch.long)


    return encoder_ids, encoder_mask, initial_decoder_inputs




def get_dataloader(batch_size, split, num_workers=DEFAULT_NUM_WORKERS):
    data_folder = 'data'
    dset = T5Dataset(data_folder, split)
    shuffle = split == "train"
    collate_fn = normal_collate_fn if split != "test" else test_collate_fn

    dataloader = DataLoader(
        dset, batch_size=batch_size, shuffle=shuffle, collate_fn=collate_fn,
        num_workers=num_workers,
    )
    return dataloader

def load_t5_data(batch_size, test_batch_size, num_workers=DEFAULT_NUM_WORKERS):
    train_loader = get_dataloader(batch_size, "train", num_workers=num_workers)
    dev_loader = get_dataloader(test_batch_size, "dev", num_workers=num_workers)
    test_loader = get_dataloader(test_batch_size, "test", num_workers=num_workers)
    
    return train_loader, dev_loader, test_loader


def load_lines(path):
    with open(path, 'r') as f:
        lines = f.readlines()
        lines = [line.strip() for line in lines]
    return lines

def load_prompting_data(data_folder):
    # TODO



    # return train_x, train_y, dev_x, dev_y, test_x

    raise NotImplementedError
