f = open('calc_metrics.py').read() 
f = f.replace("torch.device('cuda')", "torch.device('cpu')") 
open('calc_metrics.py', 'w').write(f) 
