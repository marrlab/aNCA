import os

input_channels = 3
resizeW = 64
resizeH = 64
# resizeW = 128
# resizeH = 128
# resizeW = 200
# resizeH = 100 

criteria = ["Focal"] #"Focal", "CE"
predicts = ["aNCA","pool1", "hNCA"] #,"resnet18","resnet_next","mobilenet_v2","squeezenet","shufflenet_v2","efficientnet_b0","convnext_tiny","mobilevitv2"] #
train_sets = ["AML"]
#"AML", "MLL", "CIFAR10", "SIPAKMED", "Urine", "PBC", "Malaria", "CRC", "CRC_nonorm", "PatchCamelyon"
folds = [1]
learning_rates = [4e-4] #[4e-4, 4e-3, 1e-3] 
att_percent = [0.1] #[0.05, 0.1, 0.2, 0.5]

prefix = "runfiles/"
if os.path.exists(prefix + "run.sh"):
    os.remove(prefix + "run.sh")

f = open(prefix + "run.template", "r")
sh = open(prefix + "run.sh", "w")

sh.writelines("#!/bin/bash\n\n")

lines = f.readlines()


for criterion in criteria:
    for predict in predicts:
        for train_set in train_sets:
            for fold in folds:
                for lr in learning_rates:
                    for ap in att_percent:
                
                        c = lines.copy()
                        for i in range(len(c)):
                            c[i] = c[i].replace("@t@", train_set)
                            c[i] = c[i].replace("@p@", predict)
                            c[i] = c[i].replace("@c@", criterion)
                            c[i] = c[i].replace("@i@", str(input_channels))
                            c[i] = c[i].replace("@x@", str(resizeW))
                            c[i] = c[i].replace("@y@", str(resizeH))
                            c[i] = c[i].replace("@f@", str(fold))
                            c[i] = c[i].replace("@lr@", str(lr))
                            c[i] = c[i].replace("@ap@", str(ap))

                        path = "sb-" + train_set + "-" + predict + "-" + criterion + "-" + str(input_channels) + "-" + str(resizeW) + "-" + str(resizeH) + "-" + str(lr) + "-" + str(ap) + "+" + str(fold) + ".cmd"
                        with open(path, "w") as g:
                            g.writelines(c)
                            g.flush()
                            g.close()

                        sh.writelines("sbatch " + path + "\n")

sh.flush()
sh.close()


