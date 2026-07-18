clc;
clear;
close all;
warning off;
%%%%%%%%%%%%%%%%%%%%%%%%%
ResNet18=[91.21 90.82 91.01];
DarkNet19=[91.61 91.446 91.54];
MobileNetV2=[93.71 93.53 93.62];
ShuffleNet=[93.21 93.20 93.20];
GoogleNet=[90.15 89.80 89.85];
AlexNet=[92.72 92.59 92.66];
VGG16=[91.15 90.99 91.07];
MSNet_TT=[97.23 97.22 97.23];

Proposed=[98.9072 98.9064 98.9051];

y=[ResNet18;DarkNet19;MobileNetV2;ShuffleNet;GoogleNet;AlexNet;VGG16;MSNet_TT;Proposed];

x = categorical({'ResNet18','DarkNet19','MobileNetV2','ShuffleNet','GoogleNet','AlexNet','VGG16','MSNet-TT','Proposed'});
x = reordercats(x,{'ResNet18','DarkNet19','MobileNetV2','ShuffleNet','GoogleNet','AlexNet','VGG16','MSNet-TT','Proposed'});
figure(2)
bar(x,y)
ylim([70 101])
legend('Precision','Recall','F1-Score','location','north','NumColumns',3)
grid on
grid minor

















