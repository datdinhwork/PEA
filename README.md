# PEA: Power Electronics Assistant (modified from PE-GPT)

> **About this repository.** This is a modified version of
> [PE-GPT](https://github.com/XinzeLee/PE-GPT) by Fanfan Lin, Xinze Li, et al., released under the
> GNU AGPLv3 with additional terms (see [LICENSE](./LICENSE)). All credit for the original method and code
> goes to the original authors. If you use this work, please cite the original paper:
>
> F. Lin, X. Li, W. Lei, J. J. Rodriguez-Andina, J. M. Guerrero, C. Wen, X. Zhang, and H. Ma,
> "PE-GPT: a New Paradigm for Power Electronics Design," *IEEE Transactions on Industrial Electronics*,
> 2024. DOI: [10.1109/TIE.2024.3454408](https://doi.org/10.1109/TIE.2024.3454408)
>
> **Changes by Tiến Đạt (2026):**
> > **What this shows:** an LLM agent (OpenAI GPT-4o, LlamaIndex) that routes each user request to the right
> **function tool** (tool calling), answers domain questions with **RAG** over a vector index of power-electronics
> documents, and calls optimization (PSO) and simulation (PLECS) tools to design converters.
> - Added Buck converter support: PANN model (`core/model_zoo/pann_buck*.py`), optimization
>   (`core/optim/obj_func_buck.py`, `core/optim/star_metric_buck.py`), design equations
>   (`core/utils/math_equations.py`) and a PLECS model (`core/simulation/Buck.plecs`)
> - Added output-voltage and inductor-current ripple evaluation
> - Added a third RAG agent (`core/knowledge/kb/database1`) and CSV upload prompt
> - Modified the knowledge base, prompts, design stages and GUI (renamed to PEA)
> - OpenAI API key is now read from the `OPENAI_API_KEY` environment variable
>
> The original README follows below.

---

# PE-GPT: a New Paradigm for Power Electronics Design

[![DOI](https://img.shields.io/badge/DOI-10.1109/TIE.2024.3454408-cyan)](https://doi.org/10.1109/TIE.2024.3454408)
[![LinkedIn](https://img.shields.io/badge/LinkedIn-Connect--Fanfan%20Lin-blue)](https://www.linkedin.com/in/fanfanlin/)
[![ORCID](https://img.shields.io/badge/ORCID-Fanfan%20Lin-brightgreen)](https://orcid.org/0000-0002-5562-2478)
[![GitHub](https://img.shields.io/badge/Github-XinzeLee-black?logo=github)](https://github.com/XinzeLee)
[![IEEE](https://img.shields.io/badge/IEEE-Xplore-orange)](https://ieeexplore.ieee.org/document/10701612)
[![ResearchGate](https://img.shields.io/badge/ResearchGate-OpenAccess-blue)](https://www.researchgate.net/publication/384548400_PE-GPT_A_New_Paradigm_for_Power_Electronics_Design)
## Description

We lately propose PE-GPT (2024 Sep), **the first multimodal large language model (LLM) specifically designed for power electronics (PE) design**. What impedes the adoption of LLMs in the industry of power electronics mainly includes their limited technical expertise and incapability to process PE-specific data. To address these challenges, PE-GPT is enhanced by retrieval augmented generation (RAG) with customized PE knowledge base, which empowers PE-GPT with PE-specific knowledge and reasoning, while model zoo and simulation repository equip it with the capability of processing PE-specific multi-modal data. Moreover, we propose a hybrid framework that integrates an LLM agent, metaheuristic algorithms, a Model Zoo, and a Simulation Repository. 
<br><br>

<span style="font-size:20px;"><b>Keeping "AI-for-Good" as our mission, PE-GPT strives to revolutionize the paradigm for diverse power electronics design tasks.</b></b></span>


## The Proposed Hybrid Framework of PE-GPT
![The hybrid framework of PE-GPT.](https://github.com/user-attachments/assets/fa246d51-ea4e-4fce-967f-b584ee5da586)
<br>Fig. 1. The hybrid framework of PE-GPT.


## Demo Videos of PE-GPT
Demo videos of using PE-GPT for the power electronics design tasks.
<br>


**Demo Case 1:**
  * Flyback Converter Design with Component Selection

https://github.com/user-attachments/assets/5cd2e36d-b3b3-4ec4-a948-7841d27a756d

<br>

**Demo Case 2:**
  * Modulation Optimization for DAB Converters - 1

https://github.com/user-attachments/assets/53f07316-3a34-411e-86c7-fe621bb5a53c

<br>

**Demo Case 3:**
  * Modulation Optimization for DAB Converters - 2

https://github.com/user-attachments/assets/7532419a-2819-4fda-98c8-38dfe992708d

<br>

**Demo Case 4:**
  * Circuit Parameter Design for Buck Converters

https://github.com/user-attachments/assets/2e8ff52e-e2e1-41b5-9825-b0e65e2615c1


## Deploy PE-GPT on your PC
* To deploy PE-GPT on your PC, the first step is to setup your API call to OpenAI models, please see core/llm/llm.py for more details. <br>
* If you want to interact with Plecs software to simulate the designed modulation for DAB, you need to enable the xml-rpc interface in Plecs settings,
and to add the directory "core/simulation/devices" in the device library searching path in plecs.
<br><br>
```bash

# clone the github repository
git clone https://github.com/XinzeLee/PE-GPT

# change the current working directory
cd PE-GPT

# install all required dependencies
pip install -r requirements_specific.txt

# run the GUI and chat with PE-GPT
streamlit run main.py

```
<br><br>

## Reference
@reference: Fanfan Lin, Xinze Li, Weihao Lei, Juan J. Rodriguez-Andina, Josep M. Guerrero, Changyun Wen, Xin Zhang, and Hao Ma, "PE-GPT: a New Paradigm for Power Electronics Design", IEEE Transactions on Industrial Electronics.
<br>
@code-author: Xinze Li (email: xinzeli831@gmail.com), Fanfan Lin (email: fanfanlin31@gmail.com)
<br>

<br><br>
## Notes
* This repository provides a simplified version of the PE-GPT methodology presented in our journal paper. Despite the simplifications, the released code preserves the overall core architecture of the proposed PE-GPT.
<br><br>
* This repository currently includes the following functions/blocks: Retrieval augmented generation, LLM agents, Model Zoo (with a physics-in-architecture neural network, PANN, for modeling DAB converters), metaheuristic algorithm for optimization, simulation verification, graphical user interface, and knowledge base. Please note that the current knowledge base is a simplified version for illustration. 

<br><br>
## License

This project is licensed under the GNU AGPLv3 with additional terms restricting commercial training.

While the code may be used freely in open source projects and in academic teaching/research, it may not be used to provide paid
courses or commercial training services. See the [GNU AGPLv3](./LICENSE) file for full terms.

