# 说明

本工程使用大模型辅助开发

google搜索AI模式用于方案讨论环境搭建

claude code配置mimo-v2-pro进行开发

参考：[Tutorial 3: Train SimCLR on Clothing](https://docs.lightly.ai/self-supervised-learning/tutorials/package/tutorial_simclr_clothing.html#lightly-simclr-tutorial-3)

## Claude Code 配置
依赖：git for windows、node

参考：[Claude Code 配置](https://platform.xiaomimimo.com/#/docs/integration/claude-code)

# 环境搭建

硬件环境

`CUDA Version: 12.2`

虚拟环境
```shell
conda create -n torch_gpu_py310 python=3.10 -y                                                                                                                                                                                                
conda activate torch_gpu_py310                                                                                                                                                                                                                
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121                                                                                                                                                              
pip install lightly                                                                                                                                                                                                                           
pip install scikit-learn                                                                                                                                                                                                                      
pip install matplotlib                                                                                                                                                                                                                        
pip install tensorboard
pip install pandas
```
