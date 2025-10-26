import cv2 as cv
from lib.img_prc.masking import Mask            # Camada 1: Image Processing
from lib.dac.detection import Detector          # Camada 2: Deteção e análise
from lib.dac.classification import Classifier   # Camada 3: Classificação
from lib.visual.visualization import Visualizer # Camada 4: Visualização

class Pipeline:
    """
    Pipeline principal que orquestra todo o processo de detecção e classificação de peças Lego.
    """
    def __init__(self):
        """
        Inicializa a pipeline com todos os componentes necessários.
        Params:
            use_separation (bool): Se True, aplica separação morfológica para peças conectadas
        """
        # Inicialização dos componentes
        self.mask_generator = Mask()
        self.detector = Detector()
        self.classifier = Classifier()
        self.visualizer = Visualizer()
        # Resultados do pipeline
        self.original_img = None
        self.processed_mask = None
        self.detected_pieces = []
        self.classification_results = []
    
    def run(self, img_path):
        """
        Executa o pipeline completo em uma imagem.
        Params:
            img_path (str): Caminho para a imagem de entrada
        Returns:
            tuple: (imagem_original, imagem_resultado, estatísticas)
        """
        # 1. Inicializar
        self.original_img = cv.imread(img_path)
        if self.original_img is None:
            raise ValueError(f"Erro: Não foi possível carregar a imagem {img_path}.")
        # 2. Processamento de imagem
        mask = self.mask_generator.generate(self.original_img)
        self.processed_mask = mask
        # 3. Deteção e análise
        self.detected_pieces = self.detector.detect(self.processed_mask)
        # 5. Classificação
        self.classification_results = self.classifier.classify(self.detected_pieces)
        # 6. Visualização
        result_image = self.visualizer.draw_combined(
            self.original_img, 
            self.detected_pieces, 
            self.classifier.results
        )
        return self.original_img, result_image, self.get_statistics()
    
    def get_statistics(self):
        """
        Retorna estatísticas do processamento.
        
        Returns:
            dict: Estatísticas de detecção e classificação
        """
        stats = self.detector.stats() or {}
        
        # Contagem por tipo
        type_counts = {}
        for piece, piece_type in self.classifier.pieces:
            type_counts[piece_type] = type_counts.get(piece_type, 0) + 1
        
        stats["classification"] = type_counts
        stats["total_classified"] = len(self.classifier.pieces)
        
        return stats
    
    def show(self, img):
        """
        Mostra os resultados numa janela.
        Params:
            img: Imagem com resultados desenhados
        """
        cv.imshow("Resultado", img)
        cv.waitKey(0)
        cv.destroyAllWindows()
    
    def save(self, result_image, output_path):
        """
        Salva a imagem com resultados.
        Params:
            result_image: Imagem com resultados
            output_path (str): Caminho para salvar a imagem
        """
        cv.imwrite(output_path, result_image)
        print(f"Resultados salvos em: {output_path}")
    
    def stats(self):
        """Imprime estatísticas no console."""
        stats = self.get_statistics()
        print(f"Peças detectadas: {stats.get('total_pieces', 0)}")
        print(f"Peças completas: {stats.get('complete_pieces', 0)}")
        print(f"Peças parciais: {stats.get('partial_pieces', 0)}")
    
        print("\nCLASSIFICAÇÃO:")
        for piece_type, count in stats.get('classification', {}).items():
            print(f"  {piece_type.value}: {count}")