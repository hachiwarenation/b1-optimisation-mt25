import numpy as np

class Steepest():
    def __init__(self):
        pass

    def guess(self,funct,x,y):
        # Get search direction
        px,py = funct.gradient(x,y)
        p = (-px,-py)
        # Get step length
        alpha = -np.dot(p,p)/np.dot(p,np.dot(funct.hessian(x,y),p))
        # Update values of x and y
        xg,yg = (x+alpha*px,y+alpha*py)
        return xg,yg