# 数据载入基础及观察
## 导入numpy 和 pandas
```python 
import numpy as np
import pandas as pd
```

## 载入数据
### 相对路径载入
```python 
df = pd.read_csv('train.csv')
df.head(3)
```
### 绝对路径载入
```python
df = pd.read_csv('/Users/Documents/HandOndataAnalysis/train.csv')
df.head(3)
```

## 每1000行是一个数据模块，逐块读取
```python
chunker = pd.read_csv('train.csv', chunksize = 1000)
```

## 表头更改为中文

```python 
df = pd.read_csv('train.csv', names=['乘客ID','是否幸存','仓位等级','姓名','性别','年龄','兄弟姐妹个数','父母子女个数','船票信息','票价','客舱','登船港口'],index_col='乘客ID',header=0)
df.head()
```

## 初步观察
```python 

df.info()
df.head(10)
df.tail(10)
df.isnull().head()
df.to_csv('train_chinese.csv')

```

# pandas 基础
## DataFrame 和 Series
```python 
import numpy as np
import pandas as pd

sdata = {'Ohio': 35000, 'Texas': 71000, 'Oregon': 16000, 'Utah': 5000}
example_1 = pd.Series(sdata)

data = {'state': ['Ohio', 'Ohio', 'Ohio', 'Nevada', 'Nevada', 'Nevada'],
        'year': [2000, 2001, 2002, 2001, 2002, 2003],'pop': [1.5, 1.7, 3.6, 2.4, 2.9, 3.2]}
example_2 = pd.DataFrame(data)

df = pd.read_csv('train.csv')
df.head(3)

# 查看DataFrame数据的每列的名称
df.columns

# 查看"Cabin"这列的所有值 [有多种方法]
df['Cabin'].head(3)

# 加载文件"test_1.csv"，然后对比"train.csv"，看看有哪些多出的列，然后将多出的列删除
df_test = pd.read_csv('test_1.csv')
df_test.head(3)

# 删除多余的列
del df_test['a']
df_test.head(3)

# 将['PassengerId','Name','Age','Ticket']这几个列元素隐藏，只观察其他几个列元素
df.drop(['PassengerId','Name','Age','Ticket'],axis=1).head(3)

# 以"Age"为筛选条件，显示年龄在10岁以下的乘客信息
df[df["Age"]<10].head(3)

# 以"Age"为条件，将年龄在10岁以上和50岁以下的乘客信息显示出来，并将这个数据命名为midage
midage = df[(df["Age"]>10)& (df["Age"]<50)]
midage.head(3)

# 将midage的数据中第100行的"Pclass"和"Sex"的数据显示出来
midage = midage.reset_index(drop=True)
midage.head(3)

# 将midage的数据中第100行的"Pclass"和"Sex"的数据显示出来
midage.loc[[100],['Pclass','Sex']]

# 使用iloc方法将midage的数据中第100，105，108行的"Pclass"，"Name"和"Sex"的数据显示出来
midage.loc[[100,105,108],['Pclass','Name','Sex']]

# 使用iloc方法将midage的数据中第100，105，108行的"Pclass"，"Name"和"Sex"的数据显示出来
midage.iloc[[100,105,108],[2,3,4]]

```
