"""RealSG production registry, inherited from verified PartAware-v19.
One inference path; no comparison profiles, automatic AP or training hooks.
"""
VERSION = "realsg_v19_base"
SOURCE_BASIS = "PartAware-v19:dd8c09fae97539ea9f19efe4e522b8baaaa907d2"
GROUNDING_BACKEND = "dino"
from . import gpt_recognition, sam3_frontend, op3dsg_fusion, multiview_association, vlpart_graph, instance_consensus, instance_granularity, seeded_surfaces, shape_completion, canonical_geometry, proposal_validation, observed_consensus, background_consensus, identity_consensus, specular_consensus, part_geometry, thin_geometry, repeated_instances, part_body_assembly, visual_part_anchoring, axial_assembly, assembly_density, verified_suspension, enclosure_continuity, verified_cuboids, surface_densification, contact_instances, support_layers, boundary_ownership, front_continuity, face_boxes, visible_instances, residual_ownership, instance_reconciliation, component_evidence, weak_verification, existence_review, surface_regularization, consensus_ownership, support_residuals, hierarchical_masks, plane_boxes, attachment_identity, whole_object_consensus, native_assembly, visibility_ownership

RECOGNITION = gpt_recognition
FRONTEND = sam3_frontend
FUSION = op3dsg_fusion
ASSOCIATION = multiview_association
GRAPH_COMPONENTS = [vlpart_graph]
INSTANCE_REFINEMENT = instance_consensus
GEOMETRY_COMPONENTS = [instance_granularity, seeded_surfaces, shape_completion]
GEOMETRY_OUTPUT = canonical_geometry
OBJECT_VALIDATION = proposal_validation
OBSERVED_VALIDATION = observed_consensus
BACKGROUND_VALIDATION = background_consensus
IDENTITY_VALIDATION = identity_consensus
SURFACE_VALIDATION = specular_consensus
PART_GEOMETRY = part_geometry
MEASURED_REFINEMENT = [thin_geometry, repeated_instances, part_body_assembly, visual_part_anchoring, axial_assembly, assembly_density]
FINAL_GEOMETRY = [verified_suspension, enclosure_continuity, verified_cuboids, surface_densification, contact_instances, support_layers, boundary_ownership, front_continuity, face_boxes, visible_instances, residual_ownership, instance_reconciliation, component_evidence, weak_verification, existence_review, surface_regularization, consensus_ownership, support_residuals]
HIERARCHY_VALIDATION = hierarchical_masks
BOX_FITTING = plane_boxes
AXIAL_VALIDATION = attachment_identity
BODY_CONTINUITY = enclosure_continuity
POST_PUBLICATION = []
WHOLE_OBJECT_VALIDATION = whole_object_consensus
SURFACE_ASSEMBLY = native_assembly
OWNERSHIP_VALIDATION = visibility_ownership
