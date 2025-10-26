# filename: psColor Module
import math
import numpy as np

def Gray2PseudoColor(grayImage, colorMap):
    """
    Converte uma imagem em tons de cinza para uma imagem colorida utilizando um mapa de cores.
    Params:
        grayImage (np.ndarray): Imagem em tons de cinza com shape (height, width) e tipo np.uint8
        colorMap (np.ndarray): Mapa de cores com shape (colorNum, 3) e tipo np.uint8
    Returns:
        np.ndarray: Imagem colorida com shape (height, width, 3) e tipo np.uint8
    """
    imageDim = grayImage.shape
    colorImage = np.zeros((imageDim[0],imageDim[1],3), dtype=np.uint8)
    colormapDim = colorMap.shape
    for i in range(colormapDim[0]):
        inds = np.nonzero(grayImage==i)
        colorImage[inds] = (colorMap[i,0],colorMap[i,1],colorMap[i,2])
    return colorImage

def CreateColorMap(colorNum, firstColorBlack = 0):
    """
    Cria um mapa de cores para uma imagem em tons de cinza.
    Params:
        colorNum (int): Número de cores a serem criadas
        firstColorBlack (int): Indica se a primeira cor deve ser preta (default: 0)
    Returns:
        np.ndarray: Mapa de cores com shape (colorNum, 3) e tipo np.uint8
    """
    colorMap = np.zeros( (colorNum, 3), dtype=np.uint8)
    for i in range(colorNum):
        colorMap[i,0] = int(round(255*abs(math.sin(1.0*i*math.pi/2/colorNum))))
        colorMap[i,1] = int(round(255*abs(math.sin(1.0*i*math.pi/2/colorNum+math.pi/2))))
        colorMap[i,2] = int(round(255*abs(math.sin(1.0*i*math.pi/colorNum))))
    if firstColorBlack:
        colorMap[0,0] = 0
        colorMap[0,1] = 0
        colorMap[0,2] = 0
    return colorMap
