# 原論文から解き明かす生成AI 正誤表

ページ数は紙書籍のものです。
数が多いので、理解の妨げになる誤りとそれ以外の誤り（単純な typo や表記揺れなど）とを分けて書いています。

## 理解の妨げになる誤り

| ページ | 誤 | 正 | 修正対応 | コメント |
| --- | --- | --- | --- | --- |
| 76 | 実装上は複雑なことはなく、数式で書けば以下のようになる。 | 数式で書けば以下のようになる（同じ特徴量から作っているので $`Q,K,V \in \mathbb{R}^{n \times d_{\text{model}}}`$ となることに注意）。 | 第3刷 | これは厳密には誤りではないですが、前節と記号が同じで違うものを扱っていて混乱をきたすものです。[@phys_yoshiki](https://x.com/phys_yoshiki) さんありがとうございます。 |
| 83 | $`W_{1} \in \mathbb{R}^{d_{\text{model}} \times d_{\text{ff}}}, W_{2} \in \mathbb{R}^{d_{\text{ff}} \times d_{\text{model}}}`$ | $`W_{1} \in \mathbb{R}^{d_{\text{ff}} \times d_{\text{model}}}, W_{2} \in \mathbb{R}^{d_{\text{model}} \times d_{\text{ff}}}`$ | 第3刷 | [@phys_yoshiki](https://x.com/phys_yoshiki) さんありがとうございます。 |
| 112 | $`\mathrm{Attend} (\{\boldsymbol{h}\}, S) = \left( a(\boldsymbol{h}_i, S_i) \right)_{i \in \{i, \dots, n\}}`$ | $`\mathrm{Attend} (\{\boldsymbol{h}\}, S) = \left( a(\boldsymbol{h}_i, S_i) \right)_{i \in \{1, \dots, n\}}`$ | 第3刷 | [@phys_yoshiki](https://x.com/phys_yoshiki) さんありがとうございます。 |
| 155 | 図5.6 逆拡散過程の $`\mathbf{x}_{T-1}`$ から $`\mathbf{x}_{T}`$ の方向に矢印が向いている | 矢印の向きが逆 | N/A | 矢印の向きが逆で $`\mathbf{x}_{T}`$ から $`\mathbf{x}_{T-1}`$ の方向に矢印が向いているのが正しいです。 |
| 158 | $`\begin{aligned} \lim_{dt \to 0} \frac{1}{dt} \int_{-\infty}^{\infty} dy ~ u(t,y;t+dt,z)(z-y) &= b(t,z) && \text{(5.9)} \\ \lim_{dt \to 0} \frac{1}{dt} \int_{-\infty}^{\infty} dy ~ u(t,y;t+dt,z)(z-y)^2 &= a(t,z) && \text{(5.10)} \end{aligned}`$ | $`\begin{aligned} \lim_{dt \to 0} \frac{1}{dt} \int_{-\infty}^{\infty} dy ~ u(t,z;t+dt,y)(y-z) &= b(t,z) && \text{(5.9)} \\ \lim_{dt \to 0} \frac{1}{dt} \int_{-\infty}^{\infty} dy ~ u(t,z;t+dt,y)(y-z)^2 &= a(t,z) && \text{(5.10)} \end{aligned}`$ | N/A | [@mtanakakumw](https://github.com/mtanakakumw) さんありがとうございます。 |
| 164 | $$=\frac{1}{Z}\exp\left( -\frac{1}{2\beta_t}\left(\mathbf{x}\_t-\sqrt{1-\beta_t}\mathbf{x}\_{t-1}\right)^2\right) \exp\left(\frac{1}{2(1-\bar{\alpha}\_{t-1})}\left(\mathbf{x}\_{t-1}-\sqrt{\bar{\alpha}_{t-1}}\mathbf{x}_0\right)^2\right)$$<br>$$\times\exp\left(-\frac{1}{2(1-\bar{\alpha}_t)}\left(\mathbf{x}_t-\sqrt{\bar{\alpha}_t}\mathbf{x}_0\right)^2\right)$$ | $$=\frac{1}{Z}\exp\left(-\frac{1}{2\beta_t}\left(\mathbf{x}\_t-\sqrt{1-\beta_t}\mathbf{x}\_{t-1}\right)^2\right) \exp\left(-\frac{1}{2(1-\bar{\alpha}\_{t-1})}\left(\mathbf{x}\_{t-1}-\sqrt{\bar{\alpha}_{t-1}}\mathbf{x}_0\right)^2\right)$$<br>$$\times\exp\left(\frac{1}{2(1-\bar{\alpha}_t)}\left(\mathbf{x}_t-\sqrt{\bar{\alpha}_t}\mathbf{x}_0\right)^2\right)$$ | N/A |[@mtanakakumw](https://github.com/mtanakakumw) さんありがとうございます。 |
| 164 | $$-\frac{1}{2}Ax^2+Bx = -\frac{A}{2}\left(x + \frac{B}{A}\right)^2 + (\text{const})$$ | $$-\frac{1}{2}Ax^2+Bx = -\frac{A}{2}\left(x - \frac{B}{A}\right)^2 + (\text{const})$$ | N/A | [@mtanakakumw](https://github.com/mtanakakumw) さんありがとうございます。 |
| 165 | $L_{t-1} = \mathbb{E}_{q(\mathbf{x}\_{0:T})}[\cdots]$ | $L_{t-1} = \mathbb{E}_{q(\mathbf{x}_0,\mathbf{x}_t)}[\cdots]$ | N/A | 式(5.30)でこの表記でも誤りではありませんが変数が $\mathbf{x}\_{t}, \mathbf{x}\_{0}$ のみのためこのように書いた方が適切です。 [@mtanakakumw](https://github.com/mtanakakumw) さんありがとうございます。 |
| 171 | 図5.13 CIFAR-10で学習した拡散モデルを用いて画像を生成する際に、左端を $\mathbf{x}\_0$ 、右端を $\mathbf{x}\_{T}$ として途中のタイムステップの画像を表示した結果。 | 図5.13 式(5.25)を $`x_0`$ について解くことで得られる $`x_0`$ の推定量 $`(\mathbf{x}_{t} - \sqrt{1 - \bar{\alpha}_t} \mathbf{\varepsilon}\_{\theta} ) / \sqrt{\bar{\alpha}_t}`$ の推移を、左端（$`t=T`$）から右端（$`t=0`$）に向けて示した結果。CIFAR-10を使った結果であり、生成プロセスの終盤（$`t=0`$ 付近）になるほど元のデータ分布に近い画像が得られることが分かる。 | N/A | [@mtanakakumw](https://github.com/mtanakakumw) さんありがとうございます。 |

## それ以外の誤り

| ページ | 誤 | 正 | 修正対応 | コメント |
| --- | --- | --- | --- | --- |
| 16 | それゆえに論文という体で出されているにも関わらず | それゆえに論文という体で出されているにもかかわらず | 第3刷 | 逆説の意味なので関わらずだと不適切なので修正です。[@phys_yoshiki](https://x.com/phys_yoshiki) さんありがとうございます。 |
| 16 | https://arxiv.org/abs/1803.11175/v2 | https://arxiv.org/abs/1803.11175v2 | 第3刷 | バージョン番号は `/` なしで付与する必要があります。[@phys_yoshiki](https://x.com/phys_yoshiki) さんありがとうございます。 |
| 26 | フーリエ変換 | Fourier変換 | 第3刷 | 図2.1中の表記で、本書では人物名は英語表記しています。[@phys_yoshiki](https://x.com/phys_yoshiki) さんありがとうございます。 |
| 36 | I love reproducibility | I Love Reproducibility（これに合わせて表 2.3 の love と reproducibility の頭文字の l,r は全て大文字になります） | 第3刷 | 筆者が手元で試しているトークナイザーでは頭文字を大文字にしないとサブワードの例が再現されないためです。 |
| 36 | b'\x49', b'\x20', b'\x6c', ... | b'\x49', b'\x20', b'\x4c', ... | 第3刷 | 1 つ上の修正に合わせた修正になります。 |
| 36 | I, ␣love, ␣reproduc, ibility | I, ␣Love, ␣Reprodu, cibility | 第3刷 | 筆者が手元で試しているトークナイザーの分割はこの結果を返します。 |
| 52 | 前に空白のあるなしにかかわらず | 前に空白のあるなしに関わらず | 第3刷 | 関係なくの意味なのでそれに合わせた修正です。 |
| 56 | データがMarkov過程に基づいているにも関わらず | データがMarkov過程に基づいているにもかかわらず | 第3刷 | 逆説の意味なので関わらずだと不適切なので修正です。 |
| 58 | ユニグラム言語モデル$`Q \in \mathcal{Q}_{\mathrm{1-gram}}`$ | ユニグラム言語モデル$`Q \in \mathcal{Q}_{\text{1-gram}}`$ | 第3刷 | 本書では `\mathcal{Q}_{\text{1-gram}}` で統一しています。[@phys_yoshiki](https://x.com/phys_yoshiki) さんありがとうございます。 |
| 68 | 線型結合 | 線形結合 | 第3刷 | 本書では線形で統一しています。他にも表記揺れしているところがありますが線形で読み替えてください。[@phys_yoshiki](https://x.com/phys_yoshiki) さんありがとうございます。 |
| 70 | 迷えば、破れる | 迷えば、敗れる | N/A | 図3.4中の表記が間違えているので修正です。 |
| 72 | レーベンシュタイン距離 | Levenshtein 距離 | 第3刷 | 図3.6中の表記で、本書では人物名は英語表記しています。[@phys_yoshiki](https://x.com/phys_yoshiki) さんありがとうございます。 |
| 72 | query は | クエリーは | 第3刷 | 図3.6のキャプションで、本書ではクエリーとカタカナで統一しています。[@phys_yoshiki](https://x.com/phys_yoshiki) さんありがとうございます。 |
| 73 | $`(i = 1, \dots n)`$ | $`(i = 1, \dots, n)`$ | 第3刷 | 式(3.10)の上で、カンマ漏れです。[@phys_yoshiki](https://x.com/phys_yoshiki) さんありがとうございます。 |
| 76 | 迷えば、破れる | 迷えば、敗れる | N/A | 図3.9中の表記が間違えているので修正です。 |
| 76 | $`\mathrm{Concatenate} (\mathrm{head}_1, \cdots, \mathrm{head}_H) W^{{\mathrm{out}}}`$ | $`\mathrm{Concatenate} (\mathrm{head}_1, \dots, \mathrm{head}_H) W^{{\mathrm{out}}}`$ | 第3刷 | 本書では `\dots` に統一しています。他にも表記揺れしているところがありますが `\dots` で読み替えてください。[@phys_yoshiki](https://x.com/phys_yoshiki) さんありがとうございます。 |
| 76 | $`(i = 1, \dots H)`$ | $`(i = 1, \dots, H)`$ | 第3刷 | 式(3.14)の下で、カンマ漏れです。[@phys_yoshiki](https://x.com/phys_yoshiki) さんありがとうございます。 |
| 85 | 迷えば、破れる | 迷えば、敗れる | N/A | 図3.15中の表記が間違えているので修正です。 |
| 101 | ブルームフィルター | Bloomフィルター | 第3刷 | 本書では人物名は英語表記しています。[@phys_yoshiki](https://x.com/phys_yoshiki) さんありがとうございます。 |
| 111 | i番目のトークンが前層のどのトークンと接続するかのインデックス | $`i`$番目のトークンが前層のどのトークンと接続するかのインデックス | 第3刷 | `i` の表記は数式中なのでイタリック体です。[@phys_yoshiki](https://x.com/phys_yoshiki) さんありがとうございます。 |
| 133 | $`(\Delta W_{\mathrm{FT}})`$ をこのように定義) | $`(\Delta W_{\mathrm{FT}}`$ をこのように定義) | N/A | 不要な括弧閉じです。 |
| 138 | 属性で対象者を選ぶのは法的に禁止されているので、 | 属性で対象者を選ぶのは法的に禁止されているので、For what (中略) 原論文では主張している。 | N/A | p.138 の最後で文章が切れて p.139 の最初が字下げされて段落になっていますが、ここは文章が繋がっています。 |
| 140 | N/A | これは最大化する対象であることに注意されたい。 | 第3刷 | 式(4.20)の直後に追加です。これは厳密には誤りではないですが、最小化する損失関数と最大化する目的関数で同じ記号を使っていて混乱をきたすので注意書きを追加しました。[@himkt](https://x.com/himkt) さんありがとうございます。 |
| 157 | $`\begin{aligned} P_{\ell n}(r,t) &= \sum_m P_{\ell m}(r,t-dt) P_{m n}(t-dt,t) \\ &= \sum_m \left( P_{\ell m}(r,t) - dt \frac{\partial P_{\ell m}(r,t)}{\partial t} + \mathcal{O}(dt^2)\right) P_{mn}(t-dt,t) \\ &= P_{\ell m}(r,t) -dt \left( \frac{\partial P_{\ell m}(r,t)}{\partial t} + P_{\ell n}(r,t) p_n(t) - \sum_{m\ne n}P_{\ell m}(r,t) p_m(t) \Lambda_{mn}(t)\right) + \mathcal{O}(dt^2) \end{aligned}`$ | $`\begin{aligned} P_{\ell n}(r,t) &= \sum_m P_{\ell m}(r,t-dt) P_{m n}(t-dt,t) \\ &= P_{\ell n}(r,t-dt) P_{n n}(t-dt,t) + \sum_{m\ne n} P_{\ell m}(r,t-dt) P_{m n}(t-dt,t) \\ &= P_{\ell n}(r,t-dt) \left[1-p_n(t-dt)dt\right] + \sum_{m\ne n} P_{\ell m}(r,t-dt) p_m(t-dt)\Lambda_{mn}(t-dt)dt + \mathcal{O}(dt^2) \\ &= P_{\ell n}(r,t-dt) -dt \left( p_n(t-dt) P_{\ell n}(r,t-dt) - \sum_{m\ne n} P_{\ell m}(r,t-dt) p_m(t-dt)\Lambda_{mn}(t-dt)\right) + \mathcal{O}(dt^2) \end{aligned}`$ | N/A | この式変形の方がより straightforward でした。@mtanakakumw さんありがとうございます。 |
| 158 | $`\begin{aligned} P_{\ell n}(r,t) &= \sum_m P_{\ell m}(r,r+dr) P_{m n}(r+dr,t) \\ &= \left(1-p_\ell(r)dr +\mathcal{O}(dr^2)\right) \left( P_{\ell n}(r,t) + \frac{\partial P_{\ell n}(r,t)}{\partial r}dr \right) + \sum_{m\ne n} p_\ell(r)\Lambda_{\ell m} dr P_{mn}(r,t) + \mathcal{O}(dr^2) \\ &= P_{\ell n}(r,t) + dr \left( \frac{\partial P_{\ell n}(r,t)}{\partial r} - p_\ell(r) P_{\ell n}(r,t) + p_\ell(r) \sum_{m\ne n}\Lambda_{\ell m} P_{mn}(r,t)\right) + \mathcal{O}(dr^2) \end{aligned}`$ | $`\begin{aligned} P_{\ell n}(r,t) &= \sum_m P_{\ell m}(r,r+dr) P_{m n}(r+dr,t) \\ &= P_{\ell \ell}(r,r+dr) P_{\ell n}(r+dr,t) + \sum_{m\ne\ell} P_{\ell m}(r,r+dr) P_{m n}(r+dr,t) \\ &= [1-p_\ell(r)dr] P_{\ell n}(r+dr,t) + \sum_{m\ne\ell} p_\ell(r)\Lambda_{\ell m}(r) dr P_{m n}(r+dr,t) + \mathcal{O}(dr^2) \\ &= P_{\ell n}(r+dr,t) - dr \left( p_\ell(r) P_{\ell n}(r+dr,t) - \sum_{m\ne\ell} p_\ell(r)\Lambda_{\ell m}(r) P_{m n}(r+dr,t) \right) + \mathcal{O}(dr^2) \end{aligned}`$ | N/A | この式変形の方がより straightforward でした。@mtanakakumw さんありがとうございます。 |
| 160 | フーリエ変換 | Fourier変換 | 第3刷 | 本書では人物名は英語表記しています。[@phys_yoshiki](https://x.com/phys_yoshiki) さんありがとうございます。 |
| 165 | 例えば https://www.youtube.com/watch?v=cHRdyed4-yc 参照するとよい。 | 例えば https://www.youtube.com/watch?v=cHRdyed4-yc を参照するとよい。 | 第3刷 | 脚注の 42) です。 |
| 166 | $`\mathcal{N}\!\Bigl(x;\,\mu_{\theta,i} \bigl(x_1,1\bigr),\,\sigma_1^{2}\Bigr)\,dx`$ | $`\mathcal{N}\!\Bigl(x;\,\mu_{\theta,i} \bigl(\boldsymbol{x}_1,1\bigr),\,\sigma_1^{2}\Bigr)\,dx`$ | 第2刷 | GitHub の表示の問題でうまく表示できないですが、正しくは $`\boldsymbol{x}_1`$ は太字です。 |
| 167 | $`t`$ は 1 から T までの | $`t`$ は $`1`$ から $`T`$ までの | 第2刷 | `T` の表記は数式なのでイタリック体です。[@phys_yoshiki](https://x.com/phys_yoshiki) さんありがとうございます。 |
| 179 | $`\theta_{\text{EMA}} = \alpha \times \theta_{\text{EMA}} + (1 - \alpha) \times \theta_{\text{current}}`$ | $`\theta_{\text{EMA}} = \alpha \theta_{\text{EMA}} + (1 - \alpha) \theta_{\text{current}}`$ | 第3刷 | 脚注の 63) です。本書ではスカラーの積には $`\times`$ を使いません。 |
| 180 | https://arxiv.org/abs/2302.09057 | https://arxiv.org/abs/2302.09057v1 | 第3刷 | バージョン番号の付け忘れです。 |
| 200 | リンゴの予測確率がほぼ0%だったにも関わらず | リンゴの予測確率がほぼ0%だったにもかかわらず | 第3刷 | 逆説の意味なので関わらずだと不適切なので修正です。 |
| 219 | 同様に、学習時演算量の場合は以下で表せる。 | この結果に $`C = 6NBS`$ を適用することで、学習時演算量の関係式を以下で表せる。 | 第3刷 | 論理展開が不明瞭な点の修正です。 |
| 219 | ここで、$`C = 6NB`$ である。 | （この文を削除） | 第3刷 | 1 つ上の修正により不要となります。 |
| 239 | $`\mathcal{L}_{\text{aux}}`$ | $`L_{\text{aux}}`$ | 第3刷 | GitHub の表示の問題でうまく表示できないですが、本書では損失に `\mathcal` を使いません。 |
| 240 | https://arxiv.org/abs/2404.19737 | https://arxiv.org/abs/2404.19737v1 | 第3刷 | バージョン番号の付け忘れです。 |
| 241 | $`\mathcal{L}_{k, \mathrm{MTP}}`$ | $`L_{k, \mathrm{MTP}}`$ | 第3刷 | GitHub の表示の問題でうまく表示できないですが、本書では損失に `\mathcal` を使いません。 |
| 242 | $`\mathcal{L}_{\mathrm{MTP}} = \frac{\lambda}{D} \sum_{k=1}^{D} \mathcal{L}_{k, \mathrm{MTP}}`$ | $`L_{\mathrm{MTP}} = \frac{\lambda}{D} \sum_{k=1}^{D} L_{k, \mathrm{MTP}}`$ | 第3刷 | GitHub の表示の問題でうまく表示できないですが、本書では損失に `\mathcal` を使いません。 |
| 271 | 時間感覚 | 時間間隔 | N/A | 脚注13)です。 |
| 276 | アインシュタイン方程式 | Einstein方程式 | 第3刷 | 脚注29)の表記で、本書では人物名は英語表記しています。 |
