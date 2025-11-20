import numpy as np

class Steepest():
    def __init__(self):
        pass

    def guess(self,funct,x,y):
        # Get search direction
        p = -funct.gradient(x,y)
        # Get step length
        alpha = -np.dot(p,p)/np.dot(p,np.dot(funct.hessian(x,y),p))
        # Update values of x and y
        xg,yg = (x,y) + alpha * p
        return xg,yg