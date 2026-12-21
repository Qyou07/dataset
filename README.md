机器视觉——目标缺陷检测任务：
1.详细请见dataset文件夹，此只简述dataset/README.md中未详述的内容
2.使用方法：
  （1）.终端输入——python test.py --input "(输入目录)" --output-img "(输出目录)" --output-xml "(输出目录)"
  （2）.若intput与output处于同一根目录下，在输入input详细目录后，output输出目录可简化，即--input "D:...\input\..." --output-img output/... --output-xml output/...
  （3）.若遇到找不到文件的情况，可查看test.py/run_test.bat与终端所打开的子目录是否相同，若不同，则使用cd "(test.py/run_test.bat所在目录)"
  （4）.run_log.txt中为一种简便使用方法
  （5）.除使用python test.py外，亦可使用run_test.bat，但可能存在一些问题，请自行解决
