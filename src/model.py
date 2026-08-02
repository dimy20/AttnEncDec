import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence
from typing import Literal, List

MAX_TOKENS = 256

def truncate_until_eos(y_pred: torch.Tensor, eos: int) -> List[List[int]]:
	B, MAX_LEN = y_pred.shape
	ans = []
	for i in range(B):
		for j in range(MAX_LEN):
			if y_pred[i, j] == eos:
				ans.append(y_pred[i, :j+1].tolist())
				break
	return ans

def build_mask(batch_size: int, lengths: torch.Tensor) -> torch.Tensor:
	Tx = lengths[0] # assuming lengts are in descended sorted order
	mask = torch.zeros(batch_size, Tx, dtype=torch.bool)
	for i in range(batch_size):
		for j in range(Tx):
			mask[i, j] = j < lengths[i]
	return mask

class MaxOut(nn.Module):
    """Maxout activation: splits last dim into pairs and takes the element-wise max.
    
    Input:  (B, D) where D must be even
    Output: (B, D/2)
    """
    def __init__(self):
        super().__init__()

    def forward(self, X: torch.Tensor):
		# [1, 2*h] => s = [s1, s2, s3, s4, ..... ] #
		# [[s1, s2],
		# [s3, s4]
        B, _ = X.shape
        return X.view(B, -1, 2).max(dim=-1).values

# Alignment model
class Attention(nn.Module):
	def __init__(self, annotation_size: int, aligment_width: int, device: str):
		super().__init__()
		self.Ua = nn.Linear(2*annotation_size, aligment_width, bias=False, device=device)
		self.Wa = nn.Linear(annotation_size, aligment_width, bias=False, device=device)
		self.Va = nn.Linear(aligment_width, 1, bias=False, device=device)

	#def precoup
	def forward(self, si: torch.Tensor,
					  annotations: torch.Tensor,
			 		  ua_annotations: torch.Tensor, # pre computed Ua@annotations
					  mask: torch.Tensor) -> torch.Tensor:
		"""
			Args:
				si (torch.Tensor): decoders current hidden state, shape: (B, N)
				H  (torch.Tensor): Tensor of annotations produced by Encoder, shape: (B, T, 2*N)
			Returns:
				ci (torch.Tensor): context vectors, shape (B, 2*N)
		"""


		#Adapting shapes:
		#si comes out of lstm as (1 layer, batch, hidden_size)
		#each si vector needs to broadcasted accross every annotation, so shape needs to converted to:
		#(batch, 1, hidden_size)

		#this will corectly broadcast (batch, 1, N) + (batch, Tx, N), after projecting H and si to the same space.

		#ZERO = torch.zeros(annotations.shape[-1])

		#print(annotations[:, :, ] == ZERO)

		LAYERS, B, HIDDEN_SIZE = si.shape
		si = si.view(B, 1, HIDDEN_SIZE)

		# eq(6)
		z = F.tanh(self.Wa(si) + ua_annotations) # [B, T, N]
		ei_j = self.Va(z) # dot product -> [B, T, 1], verdict layer 

		# if we dont squeze the last dimension, well be doing softmax over single values
		# we want sofmax over the vector of dot results to turn those raw dot scores into [0, 1].

		masked_eij = torch.masked_fill(ei_j, ~mask.unsqueeze(-1), -torch.inf) # match [B, T, 1]

		alpha_weights = F.softmax(masked_eij.squeeze(-1), dim=-1) #[B, T]

		# eq(5)
		# context vector, weighted sum over annotations with outputs from alignment model:
		# weights = [B, T] * annotations = (B, T, D)

		# we want to broadcast across D for annotation j, each alpha_ij, because alpha_j is the weight of jth
		# annotation vector, so element wise should span annotation vector dimension (n*2) 
		ci = torch.sum(alpha_weights.unsqueeze(-1) * annotations, dim=1)

		return ci, alpha_weights


class Encoder(nn.Module):
	def __init__(self, word_embeddings: nn.Embedding, annotation_size: int, device: str):
		super().__init__()
		self.embeddings = word_embeddings.to(device)

		self.n = annotation_size
		self.emb_size = self.embeddings.weight.shape[1]
		self.lstm = nn.LSTM(self.emb_size, annotation_size, bidirectional=True, batch_first=True, device=device)

	def forward(self, X: torch.Tensor, seq_lengths: torch.tensor):
		device = X.device
		Xemb = self.embeddings(X)
		B, T, D = Xemb.shape

		X_emb_packed = pack_padded_sequence(
			Xemb,
			lengths=seq_lengths,
			batch_first=True
		)

		# TODO: check paper initialization, leaving as zeros for now
		h0 = torch.zeros(2, B, self.n, device=device)
		c0 = torch.zeros(2, B, self.n, device=device)

		output, (_, _) = self.lstm(X_emb_packed, (h0, c0))
		annotations, lengths = pad_packed_sequence(output, batch_first=True, padding_value=0.0)
		return annotations, lengths # [B, T, 2*n]

class Decoder(nn.Module):
	def __init__(self, word_embeddings: nn.Embedding,
			  		   hidden_size: int,
					   annotations_size: int,
					   maxout_size: int,
					   attention_alignment_width: int,
					   target_vocab_size: int,
					   device: str):
		super().__init__()
		self.embeddings = word_embeddings.to(device)

		self.emb_size = self.embeddings.weight.shape[1]
		self.hidden_size = hidden_size
		self.vocab_size = target_vocab_size
		self.annotations_size = annotations_size

		self.lstm = nn.LSTM(
			input_size=self.emb_size + (annotations_size * 2), # y-1 and context vector are conctatenated
			hidden_size=hidden_size,
			batch_first=True,
			device=device
		)

		self.attn = Attention(annotation_size=annotations_size,
						      aligment_width=attention_alignment_width,
							  device=device)

		# maxout layer
		self.maxout_size = maxout_size
		self.maxout = MaxOut()
		self.Uo = nn.Linear(self.hidden_size, 2 * maxout_size, bias=False, device=device)
		self.Vo = nn.Linear(self.emb_size, 2 * maxout_size, bias=False, device=device)
		self.Co = nn.Linear(annotations_size * 2, 2 * maxout_size, bias=False, device=device)

		#output
		self.Wo  = nn.Linear(maxout_size, self.vocab_size, bias=False, device=device)

	def forward(self, prev_Y: torch.Tensor,
	   		    annotations: torch.Tensor,
				ua_annotations: torch.Tensor,
				mask: torch.Tensor,
				hi: torch.Tensor,
				memory_i: torch.Tensor
				):

		prev_Y_emb = self.embeddings(prev_Y)

		ci, _ = self.attn(hi, annotations, ua_annotations, mask) # (B, context_size)
		#Y_emb -> (B, Ty, Dy)
		combined = torch.cat([prev_Y_emb,  ci], dim=-1) # B, 1300

		_, (last_hi, last_memory) = self.lstm(combined.unsqueeze(1), (hi, memory_i)) # lstm expects input to be: [B, L, input_size], here L = 1
	
		#maxout layer
		# im using si here instead of si-1 
		ti_tilde = self.Uo(last_hi.squeeze(0)) + self.Co(ci) + self.Vo(prev_Y_emb)
		ti = self.maxout(ti_tilde)

		#output
		logits = self.Wo(ti) # y[i] # (B, Ty, V)

		return logits, last_hi, last_memory

class AttnEncoderDecoder(nn.Module):
	def __init__(self, 
			  src_word_embeddings_file: str,
			  target_word_embeddings_file: str,
			  annotation_size: int,
			  decoder_hidden_size: int,
			  decoder_maxout_size: int,
			  attention_alignment_width: int,
			  target_vocab_size: int,
			  device: str,
			  freeze_word_embeddings: bool = False,
			  ):
		super().__init__()

		src_word_emb_weights = torch.load(src_word_embeddings_file)
		target_word_emb_weights = torch.load(target_word_embeddings_file)

		self.encoder = Encoder(
			word_embeddings=nn.Embedding.from_pretrained(
				embeddings=src_word_emb_weights["weight"],
				freeze=freeze_word_embeddings,
			),
			annotation_size=annotation_size,
			device=device
		)

		self.annotations_size = annotation_size
		self.decoder_hidden_size = decoder_hidden_size
		self.target_vocab_size = target_vocab_size

		self.decoder = Decoder(
			word_embeddings=nn.Embedding.from_pretrained(
				embeddings=target_word_emb_weights["weight"],
				freeze=freeze_word_embeddings
			),
			hidden_size=decoder_hidden_size,
			annotations_size=annotation_size,
			attention_alignment_width=attention_alignment_width,
			target_vocab_size=target_vocab_size,
			maxout_size=decoder_maxout_size,
			device=device
		)
		
		# layer to initialize decoder's hidden size
		self.Ws = nn.Linear(self.annotations_size, self.decoder_hidden_size, bias=False, device=device)

	def forward(self, X: torch.Tensor, Y: torch.Tensor, X_lengths: torch.Tensor):
		B, _ = X.shape
		device = X.device
		padded_mask = build_mask(B, X_lengths).to(device)
		annotations, _ = self.encoder(X, X_lengths)

		Ty = Y.shape[1]
		y_logits = torch.zeros(B, Ty-1, self.target_vocab_size, device=device)

		# following's paper original initialization of hidden state
		hi = F.tanh(self.Ws(annotations[:, 0, self.annotations_size:]))
		hi = hi.unsqueeze(0) #(1 layer, batch, hidden_size)

		# leave as zero's?
		memory_i = torch.zeros(1, B, self.decoder.hidden_size, device=device)

		# as paper states: This doesnt need to be computed at every timestemp, since it doesnt deppend on i.
		ua_annotations = self.decoder.attn.Ua(annotations)

		for i in range(1, Ty):
			logits, next_hidden, next_memory_i = self.decoder(Y[:, i-1], annotations, ua_annotations, padded_mask, hi, memory_i)

			hi = next_hidden.clone()
			memory_i = next_memory_i.clone()

			y_logits[:, i-1] = logits

		return y_logits

	def generate_greedy(self, X: torch.Tensor, 
			  		   X_lengths: torch.Tensor, 
					   start_tok_idx: int,
					   end_tok_idx: int
					   ):

		B, _ = X.shape
		device = X.device
		padded_mask = build_mask(B, X_lengths).to(device)
		annotations, _ = self.encoder(X, X_lengths)

		# following's paper original initialization of hidden state
		hi = F.tanh(self.Ws(annotations[:, 0, self.annotations_size:]))
		hi = hi.unsqueeze(0) #(1 layer, batch, hidden_size)
		# leave as zero's?
		memory_i = torch.zeros(1, B, self.decoder.hidden_size, device=device)

		y_tokens = torch.full((B, 1), start_tok_idx, device=device)
		active = torch.ones(B, dtype=torch.bool, device=device)
		

		# same as above
		ua_annotations = self.decoder.attn.Ua(annotations)

		for i in range(1, MAX_TOKENS):
			next_logits, next_hidden, next_memory_i = self.decoder(y_tokens[:, i - 1], annotations, ua_annotations, padded_mask, hi, memory_i)

			hi = next_hidden.clone()
			memory_i = next_memory_i.clone()

			#max decoding for now
			next_token = torch.argmax(next_logits, dim=-1, keepdim=True)

			y_tokens = torch.cat([y_tokens, next_token], dim=-1)

			# if decoder outputs <EOS>, deactivate the sequence
			active = active & (next_token.view(B) != end_tok_idx)

			if not active.any():
				break

		return y_tokens

	def generate_beam_search(self, X: torch.Tensor, 
			  		   X_lengths: torch.Tensor, 
					   start_tok_idx: int,
					   end_tok_idx: int,
					   beam_width: int =3
					   ):
		B, _ = X.shape
		device = X.device

		padded_mask = build_mask(B, X_lengths).to(device)
		padded_mask = torch.repeat_interleave(padded_mask, beam_width, dim=0)

		annotations, _ = self.encoder(X, X_lengths)
		annotations = torch.repeat_interleave(annotations, beam_width, dim=0)

		# one state per beam
		hi = F.tanh(self.Ws(annotations[:, 0, self.annotations_size:]))
		# b1h b1h b1h b2h b2h b2h ... bBh bBh Bbh
		#hi = hi.repeat_interleave(beam_width, dim=0)
		hi = hi.unsqueeze(0) #(1 layer, batch * beam_width, hidden_size)
		memory_i = torch.zeros(1, B * beam_width, self.decoder.hidden_size, device=device)

		active = torch.ones(B * beam_width, dtype=torch.bool, device=device)
		y_tokens = torch.full((B * beam_width, 1), start_tok_idx, device=device)

		# same as above, precomputed
		ua_annotations = self.decoder.attn.Ua(annotations)
		beam_scores = torch.zeros(B, beam_width, device=device)

		V = self.decoder.vocab_size
		for i in range(1, MAX_TOKENS):
			next_logits, next_hidden, next_memory_i = self.decoder(y_tokens[:, i - 1], 
														  annotations,
														  ua_annotations,
														  padded_mask,
														  hi,
														  memory_i)
			# next logits is
			# b1V1, b1V2, b1V3, b2V1 b2V2 b2V2 ... bBV1 bBV2 BbV3

			log_p = torch.log_softmax(next_logits, dim=-1)

			log_p =  log_p.view(B, beam_width, -1) # [B, beam_width, V]

			candidates = beam_scores.unsqueeze(-1) + log_p # [B, K] -> [B, K, 1] + [B, K, V] = [B, K, V]

			candidates = candidates.view(B, beam_width * V) # [B,K*V]

			if i == 1:
				# all k beams in the first interation will produce the same logits
				# so lets just consider the first beam on the first iteration
				# and ignore the other k-1 beams
				candidates[:, V:] = float("-inf")

			top_value, top_index = torch.topk(candidates, k=beam_width, dim=-1)
			beam_scores = top_value

			beam_index = top_index // V
			token_id = top_index % V

			# re-order hidden states & memory
			flat = (torch.arange(B, device=device).unsqueeze(1) * beam_width + beam_index).reshape(-1)

			# (1, B*k, hidden) -> (B*k, hidden)[flat]
			next_hidden = next_hidden.squeeze(0)[flat]
			next_memory_i = next_memory_i.squeeze(0)[flat]

			# (1, B * K, hiddenm)

			hi = next_hidden.unsqueeze(0).clone()
			memory_i = next_memory_i.unsqueeze(0).clone()

			# beams can switch parent beam each step, so history and active-status
			# need to follow the same reordering as the hidden state
			y_tokens = y_tokens[flat]
			active = active[flat]

			y_tokens = torch.cat([y_tokens, token_id.view(-1, 1)], dim=-1)

			# if a beam just produced <EOS>, deactivate it
			active = active & (token_id.view(-1) != end_tok_idx)

			if not active.any():
				break

		best_beam = beam_scores.argmax(dim=1)
		best_flat = torch.arange(B, device=device) * beam_width + best_beam
		return y_tokens[best_flat]