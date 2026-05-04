f = open('torch_utils/ops/conv2d_gradfix.py').read() 
f = f.replace("input=input, weight=weight, bias=bias, stride=stride, padding=padding, output_padding=output_padding, groups=groups, dilation=dilation)", "input=input.float(), weight=weight.float(), bias=bias, stride=stride, padding=padding, output_padding=output_padding, groups=groups, dilation=dilation)") 
open('torch_utils/ops/conv2d_gradfix.py', 'w').write(f) 
