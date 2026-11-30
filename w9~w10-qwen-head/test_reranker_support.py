"""Targeted new-contract checks, not model-quality or student-core completion tests."""
import unittest
from transformers import AutoTokenizer
from pipeline import is_pending
import reranker_support as r
from student_reranker_head import PairHead, train_one_epoch


class RerankerChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tokenizer = AutoTokenizer.from_pretrained(r.MODEL, local_files_only=True, padding_side='left')

    def render(self, row):
        return self.tokenizer.apply_chat_template(r.pair_messages(row), tokenize=False, add_generation_prompt=False)

    def test_label_does_not_enter_prompt(self):
        a = {'s1':'今天下雨','s2':'今天有雨','label':0}
        b = {**a, 'label':1}
        self.assertEqual(self.render(a), self.render(b))

    def test_joint_roles_and_answer_position(self):
        text = self.render({'s1':'句子甲','s2':'句子乙'})
        self.assertIn('<Query>: 句子甲',text)
        self.assertIn('<Document>: 句子乙',text)
        self.assertIn(r.INSTRUCTION,text)
        self.assertTrue(text.endswith('</think>\n\n'))

    def test_padding_retains_final_answer_position(self):
        texts = [self.render({'s1':'短','s2':'短'}),self.render({'s1':'很长的句子'*5,'s2':'另一个句子'})]
        batch = self.tokenizer(texts,padding=True,add_special_tokens=False,return_tensors='pt')
        self.assertTrue(bool(batch['attention_mask'][:,-1].all()))
        self.assertTrue(bool((batch['input_ids'][:,-1] == batch['input_ids'][0,-1]).all()))

    def test_no_yes_single_tokens_and_order(self):
        ids = [self.tokenizer.encode(t,add_special_tokens=False) for t in ('no','yes')]
        self.assertEqual([len(x) for x in ids],[1,1])
        self.assertNotEqual(ids[0],ids[1])

    def test_student_core_has_no_pending_placeholder(self):
        # Implementation presence is distinct from unit/integration and real-data acceptance.
        self.assertTrue(all(not is_pending(f) for f in (PairHead.__init__,PairHead.forward,train_one_epoch)))


if __name__ == '__main__':
    unittest.main()
