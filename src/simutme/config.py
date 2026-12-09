# src/simutme/config.py

# The default cell type list in the pooled single-cell RNA-seq dataset, including major cell types and subtypes.
DEFAULT_CELL_TYPES = [
    'B Cells', 'Plasma B cells', 'Non-plasma B cells', 'CD4 T', 'CD4 T conv', 'CD4 Treg',
    'CD8 T', 'CD8 T effector', 'CD8 T (GZMK high)', 'Double-neg-like T',
    'Cancer Cells', 'Epithelial Cells', 'Glioma Cells',
    'DC', 'mDC', 'pDC', 'Endothelial Cells', 'Fibroblasts', 'CAFs', 'Myofibroblasts',
    'Macrophages', 'Mast Cells', 'NK', 'Neutrophils', 'Monocytes', 'T Cells'
]

# Raw column-wise extrema from DeSide Table_S3.csv (7,699 TCGA samples).
DESIDE_TCGA_CELL_PROPORTION_RANGES = {
    'Plasma B cells': (0.0, 0.239),
    'Non-plasma B cells': (0.0, 0.704),
    'CD4 T': (0.0, 0.106),
    'CD8 T effector': (0.0, 0.161),
    'CD8 T (GZMK high)': (0.0, 0.164),
    'Double-neg-like T': (0.0, 0.137),
    'Cancer Cells': (0.028, 0.996),
    'DC': (0.0, 0.165),
    'Endothelial Cells': (0.0, 0.506),
    'CAFs': (0.0, 0.716),
    'Myofibroblasts': (0.0, 0.479),
    'Macrophages': (0.0, 0.612),
    'Mast Cells': (0.0, 0.050),
    'NK': (0.0, 0.029),
    'Neutrophils': (0.0, 0.081),
    'Monocytes': (0.0, 0.069),
}

DEFAULT_CORE_MARKER_GENES = {
    'Cancer Cells': ['KRT19', 'KRT18', 'KRT8', 'EPCAM'],
    'CD4 T': ['CD4', 'IL7R'],
    'CD8 T': ['CD8A', 'CD8B'],
    'CD8 T (GZMK high)': ['GZMK'],
    'T Cells': ['CD2', 'CD3D', 'CD3E'],
    'B Cells': ['CD79A', 'MS4A1', 'VPREB3', 'DERL3', 'FKBP11', 'MZB1'],
    'DC': ['CD1C', 'CLEC10A', 'IRF8'],
    'Endothelial Cells': ['CLDN5', 'PLVAP', 'VWF'],
    'CAFs': ['MMP2'],
    'Myofibroblasts': ['MYLK', 'MYL9'],
    'Macrophages': ['C1QA', 'C1QB', 'C1QC', 'MSR1'],
    'Mast Cells': ['TPSAB1'],
    'NK': ['NKG7'],
    'Neutrophils': ['CSF3R', 'FCGR3B'],
    'Monocytes': ['CD300E', 'FCN1'],
}

DEFAULT_CORE_MARKER_GENE_LIST = tuple(
    dict.fromkeys(
        gene
        for marker_genes in DEFAULT_CORE_MARKER_GENES.values()
        for gene in marker_genes
    )
)

# Cell type to subtypes in the pooled single-cell RNA-seq dataset. And will be used to simulate the single-cell-type GEPs (sctGEPs).
# If no subtypes, the same cell type name will be used as the subtype name.
CELL_TYPE2SUBTYPE_SCT = {'B Cells': ['Non-plasma B cells', 'Plasma B cells'],
                         'CD4 T': ['CD4 T conv', 'CD4 Treg'], 'CD8 T': ['CD8 T (GZMK high)', 'CD8 T effector'],
                         'DC': ['mDC', 'pDC'], 'Endothelial Cells': ['Endothelial Cells'],
                         'Cancer Cells': ['Epithelial Cells', 'Glioma Cells'],
                         'Fibroblasts': ['CAFs', 'Myofibroblasts'], 'Macrophages': ['Macrophages'],
                         'Mast Cells': ['Mast Cells'], 'NK': ['NK'], 'Neutrophils': ['Neutrophils'],
                         'Double-neg-like T': ['Double-neg-like T'], 'Monocytes': ['Monocytes']}

DEFAULT_LOG_BASE = 2
DEFAULT_DPI = 300
