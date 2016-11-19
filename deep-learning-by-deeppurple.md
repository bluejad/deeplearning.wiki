Welcome to the deep-learning-note-by-Bengio wiki!

lists of deep learning 

[deep learning by Bengio](http://deeplearning.net)

the true data generating distribution pdata

mean squared error is the cross-entropy between the empirical distribution and a Gaussian model

均方误差是经验分布和高斯模型之间的交叉熵

**5.5 Maximum likelihood estimation**

* maximum likelihood estimation

![GitHub](https://cloud.githubusercontent.com/assets/11881750/20442188/a4049510-ae02-11e6-956c-4b1d49b44e66.png "GitHub,Social Coding")

* transfer into sum 

![GitHub](https://cloud.githubusercontent.com/assets/11881750/20442187/a402891e-ae02-11e6-86da-de7c4d74f1a8.png "GitHub,Social Coding")


* the empirical distribution p^data by defined the training data

![GitHub](https://cloud.githubusercontent.com/assets/11881750/20442186/a3dc1072-ae02-11e6-953b-4eb8f596d9dc.png "GitHub,Social Coding")

* 解释最大似然估计的一种方法是将其视为最小化由训练集定义的经验分布pdata和模型分布之间的不相似性，两者之间的不相似度由KL散度测量 

  KL散度 KL divergence

![GitHub](https://cloud.githubusercontent.com/assets/11881750/20443572/536d59ce-ae08-11e6-98dc-87276871cdb9.png "GitHub,Social Coding")

* This means when we train the model to minimize the KL divergence, we need only minimize

![GitHub](https://cloud.githubusercontent.com/assets/11881750/20444024/5e09dedc-ae0a-11e6-83ea-01c283283ac2.png "GitHub,Social Coding")

* Any loss consisting of a negative log-likelihood is a cross entropy between the empirical distribution deﬁned by the training set and the model

  任何由负对数似然组成的损失是由训练集和模型定义的经验分布之间的交叉熵

* the true data generating distribution pdata mean squared error is the cross-entropy between the empirical distribution and a Gaussian model

  均方误差是经验分布和高斯模型之间的交叉熵

* the true data generating distribution pdata

  真实数据生成分布pdata

* the conditional maximum likelihood estimator 

![GitHub](https://cloud.githubusercontent.com/assets/11881750/20454389/ce505e58-ae7a-11e6-8c98-e6a4581bec24.png "GitHub,Social Coding")

  this is

* the conditional maximum likelihood estimator

![GitHub](https://cloud.githubusercontent.com/assets/11881750/20454396/e7efcdbc-ae7a-11e6-8766-27f21f7a1a3b.png "GitHub,Social Coding")

* the conditional distribution p(y|x)

![GitHub](https://cloud.githubusercontent.com/assets/11881750/20454523/43ae0b02-ae7e-11e6-902d-bf623cb41fb1.png "GitHub,Social,Coding")

   ** p^(x;w) ** the prediction of the mean of the Gaussian 高斯的均值预测

* the conditional log-likelihood 
![GitHub](https://cloud.githubusercontent.com/assets/11881750/20454581/d943f626-ae7f-11e6-9890-21c9e0f07dc8.png "GitHub,Social,Coding")











> ****[shaoshao]****

`print 'hello github--Markdown'`

***


***
 Table of Contents

>[shaoshao]
>>[shaoshao]

Acknowledgements


* Notation
- 1 Introduction
+ Part I: Applied Math and Machine Learning Basics
1. 2 Linear Algebra
2.3 Probability and Information Theory
3.4 Numerical Computation         <img src="https://avatars2.githubusercontent.com/u/3265208?v=3&s=100" alt="GitHub" title="GitHub,Social Coding" width="50" height="50" />
5 Machine Learning Basics<img src="https://cloud.githubusercontent.com/assets/11881750/20399078/992c8568-ad2a-11e6-96f0-140c4ffe5bc3.jpg" alt="GitHub" title="GitHub,Social Coding" width="100" height="200"/>
Part II: Modern Practical Deep Networks
6 Deep Feedforward Networks
7 Regularization for Deep Learning
8 Optimization for Training Deep Models
9 Convolutional Networks
10 Sequence Modeling: Recurrent and Recursive Nets
11 Practical Methodology
12 Applications
Part III: Deep Learning Research
13 Linear Factor Models
14 Autoencoders
15 Representation Learning
16 Structured Probabilistic Models for Deep Learning
17 Monte Carlo Methods
18 Confronting the Partition Function
19 Approximate Inference
20 Deep Generative Models
Bibliography
Index


![GitHub][github]

[github]: https://cloud.githubusercontent.com/assets/11881750/20398548/ced7d318-ad28-11e6-8af1-6141677ea23c.jpg     

![GitHub][github]
[github]:https://cloud.githubusercontent.com/assets/11881750/20399072/99012634-ad2a-11e6-85fc-89182df3f267.jpg

Chapter 5  Machine Learning Basics
貌似解决这几种问题
Classification 分类
Classification with missing inputs 缺失输入分类
Regression 回归
Transcription 转化
Machine translation 机器翻译
Structured output 结构性输出
Anomaly detection 异常检测
Synthesis and sampling 合成和取样
Imputation of missing values 缺失值的插补
Denoising 去噪
Density estimation or probabilty mass function estimation 密度估计或概率质量函数估计
5.1 Liner Regression

wT weight
x feature

    mean squared error   均方误差

m  matrix矩阵

       通过得到的测试预测值
      测试特征数据的矩阵
        测试的真实值
![GitHub][github]
[github]:https://cloud.githubusercontent.com/assets/11881750/20398551/cee10bea-ad28-11e6-8ebd-fc93779d2a41.jpg
当 =   时， = 0 

that is  预测值等于真实值，预测总确率达到100%
[github上传本地图片](http://xianbai.me/learn-md/article/syntax/images.html)
so  increases，error increases

5.2 Capacity, Overﬁtting and Underﬁtting

To minimize, must minimize
To minimize ，we can simply solve for where its gradient is 0:

<table>
  <tr>
    <td>1</td>
    <td>2</td>
  </tr>
  <tr>
    <td>3</td>
    <td>4</td>
  </tr>
</table>

H1
=========
H2
-----------------


(Left) Observe that linear regression learns to set w1 such that the line y = w1x comes as close as possible to passing through all the
training points
 (Right) The plotted point indicates the value of w1 found by the normal equations, which we can see minimizes the mean squared error on the training set






 linear function线性函数

affine function函数     still looks like a line, but it need not pass through the origin
b bais intercept 偏置 截距
the generalization error called the test error
通过测量集的性能来评估泛化误差
In our linear regression example, we trained the model by minimizing the training error


but we actually care about the test error,

Question
如何通过训练误差得到测试误差
Answer
Make the training error small
Make the gap between training and test error small

question
这两个问题又会引出两个问题underfitting and overfitting
underfitting occuers----training error not sufficiently low     sufficiently low 足够低 足够小
overfitting occurs----the gap between the training error and the test error is too large
Answer
We can control whether a model is more likely to overﬁt or underﬁt by altering its capacity

about capacity
Question
low capacity----training is hard
large capacity----overfitting 
Answer
polynomials method


compare
     Underfitting

    Appropriate capacity
    Overfitting


Typical relationship between capacity and error

Optimal capacity of training exmaples



5.2.2 Regularization



Regularization is any modiﬁcation we make to a learning algorithm that is intended to reduce its generalization error but not its training error
5.4 Estimators, Bias and Variance
5.4.1 Point Estimation



 5.4.2 Bias
The bias of an estimator is defined as


Bernoulli Distribution






Gaussian Distribution Estimator




A common estimator of the Gaussian mean parameter is known as the sample mean





 Thus we ﬁnd that the sample mean is an unbiased estimator of Gaussian mean parameter
Estimators of the Variance of a Gaussian Distribution
The ﬁrst estimator of σ2 we consider is known as the sample variance

whereis the sample mean 是平均样本



Therefore, the sample variance is a biased estimator


We have two estimators: one is biased and the other is not

5.4.3 Variance and Standard Error
The variance of an estimator is simply the variance
where the random variable is the training set. Alternately, the square root of the variance is called the standard error, denoted




5.4.4 Trading oﬀ Bias and Variance to Minimize Mean Squared Error
mean squared error (MSE)