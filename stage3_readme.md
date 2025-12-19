## Stage3 的数学定义
* 对用户的每一条微博 ( content_clean_i )
* 用同一个中文 BERT 编码：
  [
  v_i = \text{BERT}(content_clean_i)
  ]
* 对该用户所有微博向量做平均池化：
  [
  V_{user} = \frac{1}{N} \sum_{i=1}^{N} v_i
  ]
